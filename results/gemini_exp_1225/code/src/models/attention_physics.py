"""方案 A：物理核化交叉注意力 + 稳态零点锚定 + 带符号过冲记忆。

逐项修复原 joint.py 的 5 大结构缺陷：
1. use_subpatch_d:   融入亚 patch 1Hz 相对轨迹 D (B, 8, 64)，消除 16s patch 瞬态盲区；
2. use_multi_query:  设 5 个命名物理响应专属查询 [Wf, T50, T30, Ps30, Nf]，替代单 [REG] 与 repeat_interleave(4,0)；
3. use_asym_kernel:  多头快/中/慢热力学衰减核 alpha_{r,h}(c_dyn) * dt_p，替代静态线性 Δq + RoPE 相位偏置；
4. use_signed_value: 允许非凸组合的带符号过冲/微分相位超前 Value 分支；
5. use_zero_gate:    乘以仅由瞬态能量 e_tr 驱动的原点门控 tanh(gamma * e_tr)，无需两次前向减 constant 即可精确归零！
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsCrossAttentionHead(nn.Module):
    """面向燃机多时间尺度动态残差的可消融物理核化交叉注意力头。

    输入：
        h_tokens: (B, P, D_tsfm) 或 (B, 4, P, D_tsfm) 的冻结/微调 TSFM 时间 token（可为 None）
        D:        (B, 8, 64) 亚 patch 1Hz 相对末端轨迹
        C_dyn:    (B, 56)    非对称瞬态驱动特征（仅工况，无传感响应 y）
    输出：
        pred:     (B, 5)     动态残差预测（scale 归一空间）
        aux:      dict       注意力权重、有效时间常数、瞬态门控等可解释诊断量
    """

    def __init__(
        self,
        in_tsfm_dim: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        n_resp: int = 5,
        n_cond: int = 4,
        n_patches: int = 8,
        subpatch_dim: int = 64,
        cdyn_dim: int = 56,
        init_tau_bounds_sec: Tuple[float, float] = (1.0, 120.0),
        patch_len_sec: float = 16.0,
        use_subpatch_d: bool = True,
        use_multi_query: bool = True,
        use_asym_kernel: bool = True,
        use_signed_value: bool = True,
        use_zero_gate: bool = True,
        use_tsfm: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_resp = n_resp
        self.n_cond = n_cond
        self.n_patches = n_patches
        self.patch_len_sec = patch_len_sec
        self.use_subpatch_d = use_subpatch_d
        self.use_multi_query = use_multi_query
        self.use_asym_kernel = use_asym_kernel
        self.use_signed_value = use_signed_value
        self.use_zero_gate = use_zero_gate
        self.use_tsfm = use_tsfm

        # 键值 token 投影：将 (P, C, D_tsfm) 与亚 patch (P, C, 16) 对齐
        self.tsfm_proj = nn.Linear(in_tsfm_dim, d_model, bias=False) if use_tsfm else None
        self.sub_proj = nn.Linear(subpatch_dim // n_cond, d_model, bias=False) if use_subpatch_d else None
        self.kv_norm = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_pos = nn.Linear(d_model, d_model, bias=False)
        self.v_neg = nn.Linear(d_model, d_model, bias=False) if use_signed_value else None

        # 通道与时间相对位置距离（以秒为单位，末端 patch 为 0）
        dt = torch.arange(n_patches - 1, -1, -1, dtype=torch.float32) * patch_len_sec  # (P,)
        dt_grid = dt[:, None].expand(n_patches, n_cond).reshape(-1)  # (P*C,)
        self.register_buffer("dt_grid", dt_grid)

        # 查询构造：5 响应专属查询 vs 单共享查询
        self.q_shared = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.q_resp = nn.Parameter(torch.randn(n_resp, d_model) * 0.05) if use_multi_query else None
        self.q_mod = nn.Sequential(
            nn.Linear(cdyn_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # 物理通道亲和偏置 B[h, r, c]（允许 Wf 强化 TRA、T50 强化 T2/Mach/TRA）
        self.cond_bias = nn.Parameter(torch.zeros(n_heads, n_resp, n_cond))

        # 多时间常数非对称热力学衰减核：softplus(bias) 跨 [1s, 120s] 对数均匀初始化
        if use_asym_kernel:
            taus = torch.logspace(
                math.log10(init_tau_bounds_sec[0]),
                math.log10(init_tau_bounds_sec[1]),
                steps=n_heads,
            )
            rates = 1.0 / taus
            inv_softplus = torch.log(torch.expm1(rates).clamp_min(1e-6))
            self.alpha_net = nn.Linear(cdyn_dim, n_resp * n_heads)
            nn.init.zeros_(self.alpha_net.weight)
            with torch.no_grad():
                self.alpha_net.bias.copy_(inv_softplus.repeat(n_resp))

        # 过冲温度参数
        if use_signed_value:
            self.neg_gain = nn.Parameter(torch.full((n_heads, n_resp, 1), 0.1))

        # 稳态零点锚定门控：当瞬态能量 e_tr == 0 时输出严格为 0
        if use_zero_gate:
            self.gate_scale = nn.Parameter(torch.full((n_resp,), 2.0))
            self.gate_mod = nn.Sequential(nn.Linear(cdyn_dim, 32), nn.SiLU(), nn.Linear(32, n_resp))
            nn.init.zeros_(self.gate_mod[-1].weight)
            nn.init.zeros_(self.gate_mod[-1].bias)

        # 响应专属轻量读出头（避免原 joint.py 的 768->16 暴力压扁瓶颈）
        self.resp_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model + (0 if use_zero_gate else cdyn_dim), d_model // 2),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1),
            )
            for _ in range(n_resp)
        ])
        if use_zero_gate:
            # 稳态精确归零：直接以无偏置线性分支调制瞬态特征，避免 bias 在稳态泄出非零值
            self.zero_readouts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, d_model // 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model // 2, 1, bias=False),
                )
                for _ in range(n_resp)
            ])
        # 线性直连残差（无偏置，吃瞬态 lag/du+/du-）
        self.direct_dyn = nn.Linear(cdyn_dim - n_cond, n_resp, bias=False)
        nn.init.zeros_(self.direct_dyn.weight)

    def _align_tsfm_tokens(self, h_tokens: torch.Tensor, b: int) -> torch.Tensor:
        """统一对齐 TSFM token 至 (B, P, C, D_tsfm)。"""
        if h_tokens.dim() == 4:
            # (B, C, P, D) -> 取最近 P 个历史 patch
            if h_tokens.size(1) == self.n_cond:
                h = h_tokens[:, :, : self.n_patches, :].transpose(1, 2)  # (B, P, C, D)
            else:
                h = h_tokens[:, : self.n_patches, : self.n_cond, :]
            if h.size(1) != self.n_patches:
                h = F.interpolate(
                    h.permute(0, 2, 3, 1).reshape(b * self.n_cond, h.size(-1), h.size(1)),
                    size=self.n_patches, mode="linear", align_corners=False,
                ).reshape(b, self.n_cond, h.size(-1), self.n_patches).permute(0, 3, 1, 2)
            return h
        # (B, L, D) -> 池化/插值到 P 并广播到 C（再依赖 subpatch D 区分通道）
        l_len, d_in = h_tokens.size(1), h_tokens.size(2)
        if l_len != self.n_patches:
            h_p = F.interpolate(
                h_tokens.transpose(1, 2), size=self.n_patches, mode="linear", align_corners=False
            ).transpose(1, 2)
        else:
            h_p = h_tokens
        return h_p[:, :, None, :].expand(b, self.n_patches, self.n_cond, d_in)

    def forward(
        self,
        D: torch.Tensor,
        C_dyn: torch.Tensor,
        h_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        b = C_dyn.size(0)
        device = C_dyn.device

        # 1. 构造历史 (P, C) token
        tok = C_dyn.new_zeros(b, self.n_patches, self.n_cond, self.d_model)
        if self.use_tsfm and h_tokens is not None and self.tsfm_proj is not None:
            tok = tok + self.tsfm_proj(self._align_tsfm_tokens(h_tokens, b))
        if self.use_subpatch_d and self.sub_proj is not None:
            # D: (B, 8, 64) -> (B, 8, 4, 16)
            d_pc = D.reshape(b, self.n_patches, self.n_cond, -1)
            tok = tok + self.sub_proj(d_pc)
        tok = self.kv_norm(tok).reshape(b, self.n_patches * self.n_cond, self.d_model)

        # 2. K, V 映射
        k = self.k_proj(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)      # (B, H, PC, dh)
        v_pos = self.v_pos(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, PC, dh)
        v_neg = (
            self.v_neg(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
            if (self.use_signed_value and self.v_neg is not None)
            else None
        )

        # 3. 5 响应专属查询
        q_dyn = self.q_mod(C_dyn)[:, None, :]  # (B, 1, D)
        if self.use_multi_query and self.q_resp is not None:
            q_base = self.q_resp[None, :, :] + q_dyn  # (B, R, D)
        else:
            q_base = (self.q_shared[None, :, :] + q_dyn).expand(b, self.n_resp, self.d_model)
        q = q_base.reshape(b, self.n_resp, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, R, dh)

        # 4. 物理核化注意力 logits
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)  # (B, H, R, PC)
        # 物理通道亲和偏置
        c_bias = self.cond_bias[:, :, None, :].expand(self.n_heads, self.n_resp, self.n_patches, self.n_cond)
        logits = logits + c_bias.reshape(1, self.n_heads, self.n_resp, -1)

        eff_tau = None
        if self.use_asym_kernel:
            alpha = F.softplus(self.alpha_net(C_dyn)).view(b, self.n_resp, self.n_heads).transpose(1, 2)  # (B, H, R)
            logits = logits - alpha[..., None] * self.dt_grid[None, None, None, :]
            eff_tau = 1.0 / alpha.clamp_min(1e-6)  # 有效物理时间常数（秒）

        # 5. 正项平滑记忆 + 带符号过冲项
        attn_pos = logits.softmax(dim=-1)
        out_feat = torch.matmul(attn_pos, v_pos)  # (B, H, R, dh)
        if v_neg is not None:
            signed_w = torch.tanh(logits) * attn_pos
            out_feat = out_feat + self.neg_gain[None, ..., :] * torch.matmul(signed_w, v_neg)

        # (B, H, R, dh) -> (B, R, D)
        out_feat = out_feat.transpose(1, 2).reshape(b, self.n_resp, self.d_model)

        # 6. 稳态精确零点锚定门控
        du_only = C_dyn[:, self.n_cond :]  # 去除末端稳态 u_end，仅留纯动态差分 (52 维)
        d_energy = torch.sqrt(D.pow(2).mean(dim=(1, 2)) + 1e-16)  # (B,) — 注意: 若 D==0, sqrt(0+1e-16)=1e-8 极小
        zero_mask = ((D.abs().amax(dim=(1, 2)) > 0) | (du_only.abs().amax(dim=1) > 0)).to(D.dtype)

        preds = []
        if self.use_zero_gate:
            gate = torch.tanh(F.softplus(self.gate_scale)[None, :] * d_energy[:, None])
            gate = gate * (1.0 + 0.5 * torch.tanh(self.gate_mod(C_dyn))) * zero_mask[:, None]  # (B, R)
            for r in range(self.n_resp):
                preds.append(self.zero_readouts[r](out_feat[:, r, :]) * gate[:, r : r + 1])
            pred = torch.cat(preds, dim=1) + self.direct_dyn(du_only)
        else:
            for r in range(self.n_resp):
                preds.append(self.resp_heads[r](torch.cat([out_feat[:, r, :], C_dyn], dim=1)))
            pred = torch.cat(preds, dim=1) + self.direct_dyn(du_only)

        aux: Dict[str, torch.Tensor] = {"attn_pos": attn_pos.detach()}
        if eff_tau is not None:
            aux["eff_tau_sec"] = eff_tau.detach()
        if self.use_zero_gate:
            aux["zero_gate"] = gate.detach()
        return pred, aux
