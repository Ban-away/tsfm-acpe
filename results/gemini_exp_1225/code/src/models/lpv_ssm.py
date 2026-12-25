"""方案 B 快流：连续时间线性变参数状态空间模型（LPV-SSM，纯 PyTorch ZOH 精确离散化）。

物理依据：
    燃机气路瞬态动态可近似为工况参数调制的非线性惯性系统：
        ds/dt = -diag(alpha(c_t, du_t+, du_t-)) * s(t) + B(c_t) * [Δu_t, du_t+, du_t-]
    其中：
    - 特征根 lambda_t = exp(-dt * alpha_t) 严格位于 (0, 1)，保证 BIBO 绝对稳定、训练零发散；
    - 初始时间常数 tau_m = 1 / alpha_{0,m} 在 [0.5s, 180s] 对数均匀分布，覆盖容积/转子/热容全尺度；
    - 乘以 (1 - lambda_t) 完成零阶保持（ZOH）离散化；
    - 当输入序列恒定 (Δu == du+ == du- == 0) 时，状态 s_T 与输出精确为 0！
    - 支持接收慢流 TSFM 超网络生成的低秩调制量 (da_tsfm, db_scale, dc_tsfm)。
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LPVSSMFastStream(nn.Module):
    """1Hz 无 patch 盲区快流 LPV 状态空间模型。"""

    def __init__(
        self,
        n_cond: int = 4,
        n_states: int = 32,
        n_resp: int = 5,
        init_tau_bounds_sec: Tuple[float, float] = (0.5, 180.0),
        cond_hidden: int = 64,
        dt_sec: float = 1.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.n_cond = n_cond
        self.n_states = n_states
        self.n_resp = n_resp
        self.dt_sec = dt_sec

        # 对数均匀初始化多时间常数 [0.5s, 180s]
        taus = torch.logspace(
            math.log10(init_tau_bounds_sec[0]),
            math.log10(init_tau_bounds_sec[1]),
            steps=n_states,
        )
        rates = 1.0 / taus
        inv_sp = torch.log(torch.expm1(rates).clamp_min(1e-6))
        self.a_base = nn.Parameter(inv_sp)  # (M,)

        # 局部瞬态驱动输入维数：[Δu(4), du+(4), du-(4)] = 12
        in_dyn_dim = n_cond * 3
        # 由当前工况 u_end 与瞬态方向共同调节衰减率（每步变参数）
        self.a_mod = nn.Sequential(
            nn.Linear(n_cond + in_dyn_dim, cond_hidden),
            nn.SiLU(),
            nn.Linear(cond_hidden, n_states),
        )
        nn.init.zeros_(self.a_mod[-1].weight)
        nn.init.zeros_(self.a_mod[-1].bias)

        # 输入增益 B：对数/线性混合，无偏置保证稳态零驱动精确归零
        self.b_proj = nn.Linear(in_dyn_dim, n_states, bias=False)
        self.b_gate = nn.Sequential(
            nn.Linear(n_cond, cond_hidden // 2),
            nn.SiLU(),
            nn.Linear(cond_hidden // 2, n_states),
        )
        nn.init.zeros_(self.b_gate[-1].weight)
        nn.init.zeros_(self.b_gate[-1].bias)

        # 可选块内非线性混合（同样无偏置，严格保持 Δu=0 -> 0）
        self.state_norm = nn.LayerNorm(n_states, elementwise_affine=True)
        self.c_readout = nn.Linear(n_states, n_resp, bias=False)
        self.c_cond_mod = nn.Sequential(
            nn.Linear(n_cond, cond_hidden // 2),
            nn.SiLU(),
            nn.Linear(cond_hidden // 2, n_states),
        )
        nn.init.zeros_(self.c_cond_mod[-1].weight)
        nn.init.zeros_(self.c_cond_mod[-1].bias)
        self.drop = nn.Dropout(dropout)

    def build_dyn_inputs(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """从标准化工况窗口 U(B, 4, T) 构造逐秒相对轨迹与非对称加减速特征。

        Returns:
            u_end: (B, 4) 窗口末端稳态工况
            u_dyn: (B, T, 12) = [u_t - u_end, du_t+, du_t-]
        """
        u_t = u.transpose(1, 2)                                # (B, T, 4)
        u_end = u_t[:, -1, :]                                  # (B, 4)
        rel = u_t - u_end[:, None, :]                          # (B, T, 4)
        du = torch.zeros_like(u_t)
        du[:, 1:, :] = u_t[:, 1:, :] - u_t[:, :-1, :]
        du_pos = F.relu(du)
        du_neg = F.relu(-du)
        u_dyn = torch.cat([rel, du_pos, du_neg], dim=-1)       # (B, T, 12)
        return u_end, u_dyn

    @staticmethod
    def parallel_scan_ema(lam: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        """GPU 友好的对数空间并行前缀或轻量分块递推，求 s_t = lam_t * s_{t-1} + inp_t。

        注：T=128 时直接 128 步 TorchScript 友好循环显存最低且数值无下溢；
        对于更长序列可按 32 步块递推。这里给出精确无下溢实现（支持 float32 梯度）。
        """
        b, t_len, m = inp.shape
        # 为提升速度和避免 Python 循环过深，使用 4 段递归/标准 128 步累加（在 GPU 上 < 1ms）
        # 使用 associative doubling (仅 log2(128) = 7 次并行张量操作!)
        a = lam
        v = inp
        stride = 1
        while stride < t_len:
            a_prev = a[:, :-stride, :]
            v_prev = v[:, :-stride, :]
            a_curr = a[:, stride:, :]
            v_curr = v[:, stride:, :]
            new_v = a_curr * v_prev + v_curr
            new_a = a_curr * a_prev
            a = torch.cat([a[:, :stride, :], new_a], dim=1)
            v = torch.cat([v[:, :stride, :], new_v], dim=1)
            stride *= 2
        return v

    def forward(
        self,
        u: torch.Tensor,
        da_tsfm: Optional[torch.Tensor] = None,
        db_scale_tsfm: Optional[torch.Tensor] = None,
        dc_tsfm: Optional[torch.Tensor] = None,
        return_seq: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            u:             (B, 4, T)
            da_tsfm:       (B, M) 慢流 TSFM 超网络对衰减率的加性调制（可为 None）
            db_scale_tsfm: (B, M) 慢流 TSFM 超网络对输入增益的乘性门控（可为 None）
            dc_tsfm:       (B, M) 慢流 TSFM 超网络对读出状态的门控调制（可为 None）
        Returns:
            pred:    (B, 5) 动态残差预测
            s_last:  (B, M) 末端隐状态（用于蒸馏/正交正则）
            aux:     dict   含有效时间常数 tau_sec (B, T, M)
        """
        u_end, u_dyn = self.build_dyn_inputs(u)  # (B,4), (B,T,12)
        b, t_len, _ = u_dyn.shape

        # 逐时步衰减特征根 lambda in (0, 1)
        u_end_exp = u_end[:, None, :].expand(b, t_len, self.n_cond)
        a_logits = self.a_base[None, None, :] + self.a_mod(torch.cat([u_end_exp, u_dyn], dim=-1))
        if da_tsfm is not None:
            a_logits = a_logits + da_tsfm[:, None, :]
        alpha = F.softplus(a_logits).clamp(1e-4, 20.0)
        lam = torch.exp(-self.dt_sec * alpha)  # (B, T, M) 严格稳定

        # ZOH 驱动项（稳态时 u_dyn == 0 -> drv == 0）
        b_gain = 1.0 + 0.5 * torch.tanh(self.b_gate(u_end))  # (B, M)
        if db_scale_tsfm is not None:
            b_gain = b_gain * (1.0 + 0.5 * torch.tanh(db_scale_tsfm))
        drv = (1.0 - lam) * (self.b_proj(u_dyn) * b_gain[:, None, :])  # (B, T, M)

        # 并行前缀扫描（仅 log2(T) = 7 步！无 Python T 步循环）
        s_seq = self.parallel_scan_ema(lam, drv)  # (B, T, M)
        s_last = s_seq[:, -1, :]

        # 读出：严格保留零点特性（当 u_dyn 全 0 时 s_last == 0 -> pred == 0！）
        c_gain = 1.0 + 0.5 * torch.tanh(self.c_cond_mod(u_end))
        if dc_tsfm is not None:
            c_gain = c_gain * (1.0 + 0.5 * torch.tanh(dc_tsfm))
        s_mod = self.drop(s_last * c_gain)
        pred = self.c_readout(s_mod)

        aux: Dict[str, torch.Tensor] = {
            "tau_mean_sec": (1.0 / alpha.mean(dim=1)).detach(),   # (B, M)
            "lam_mean": lam.mean(dim=1).detach(),
        }
        if return_seq:
            aux["s_seq"] = s_seq
        return pred, s_last, aux
