"""主推旗舰架构（方案 B + A + D）：慢流 TSFM 超网络赋能快流 LPV-SSM + 仅条件驱动异方差头。

设计要点：
1. 快流 LPV-SSM 直接吃 1Hz 原始工况序列 U(B, 4, 128)，无 16s patch 盲区、BIBO 稳定、稳态精确归零；
2. 慢流 TSFM 提供工况飞行剖面上下文 (h_tokens, h_global)，低秩超网络动态调制 LPV-SSM 的 (A, B, C)，末层零初始化保证训练稳健；
3. 可选叠加方案 A 的物理核化交叉注意力残差支路（消融开关 use_phys_attn）；
4. 方案 D 条件隔离异方差头：log_b_hat = f_sigma(C_dyn)，严禁输入传感响应 y！从根本上消除 TRA 大极差误报集中而不吞噬退化信号。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention_physics import PhysicsCrossAttentionHead
from .lpv_ssm import LPVSSMFastStream


class LowRankHyperModulator(nn.Module):
    """慢流 TSFM -> 快流 LPV-SSM 的低秩超网络调制器（末层零初始化）。"""

    def __init__(self, in_dim: int, n_states: int, rank: int = 16) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, rank * 2),
            nn.SiLU(),
        )
        self.to_da = nn.Linear(rank * 2, n_states)
        self.to_db = nn.Linear(rank * 2, n_states)
        self.to_dc = nn.Linear(rank * 2, n_states)
        for layer in (self.to_da, self.to_db, self.to_dc):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h_global: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.proj(h_global)
        return self.to_da(z), self.to_db(z), self.to_dc(z)


class ConditionOnlyHeteroScaleHead(nn.Module):
    """仅条件驱动异方差尺度头：严格只接收 C_dyn（工况与调节幅度），绝不接触响应 y！"""

    def __init__(self, cdyn_dim: int = 56, n_resp: int = 5, hidden: int = 64, b_min: float = 0.05) -> None:
        super().__init__()
        self.b_min = b_min
        self.net = nn.Sequential(
            nn.Linear(cdyn_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_resp),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0.5)  # 初始尺度约 ~1.0

    def forward(self, c_dyn: torch.Tensor) -> torch.Tensor:
        return self.b_min + F.softplus(self.net(c_dyn))


class SlowFastPhysicsTSFM(nn.Module):
    """完整融合旗舰模型：TSFM 超网络 × LPV-SSM × 物理注意力 × 条件异方差。"""

    def __init__(
        self,
        tsfm_global_dim: int = 32,
        tsfm_token_dim: int = 32,
        n_states: int = 32,
        n_resp: int = 5,
        cdyn_dim: int = 56,
        hyper_rank: int = 16,
        fusion_mode: str = "hypernet",     # "none" | "hypernet" | "concat"
        use_phys_attn: bool = False,
        use_hetero: bool = True,
        b_min: float = 0.05,
        init_tau_bounds_sec: Tuple[float, float] = (0.5, 180.0),
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        self.use_phys_attn = use_phys_attn
        self.use_hetero = use_hetero

        self.fast_ssm = LPVSSMFastStream(
            n_cond=4, n_states=n_states, n_resp=n_resp,
            init_tau_bounds_sec=init_tau_bounds_sec, dropout=dropout,
        )

        self.hyper = (
            LowRankHyperModulator(tsfm_global_dim, n_states, rank=hyper_rank)
            if fusion_mode == "hypernet" else None
        )
        self.concat_head = (
            nn.Sequential(
                nn.Linear(n_states + tsfm_global_dim, 64),
                nn.SiLU(),
                nn.Linear(64, n_resp),
            )
            if fusion_mode == "concat" else None
        )
        if self.concat_head is not None:
            nn.init.zeros_(self.concat_head[-1].weight)
            nn.init.zeros_(self.concat_head[-1].bias)

        self.phys_attn = (
            PhysicsCrossAttentionHead(
                in_tsfm_dim=tsfm_token_dim,
                d_model=64,
                n_heads=4,
                n_resp=n_resp,
                use_tsfm=(fusion_mode != "none"),
                use_subpatch_d=True,
                use_multi_query=True,
                use_asym_kernel=True,
                use_signed_value=True,
                use_zero_gate=True,
                dropout=dropout,
            )
            if use_phys_attn else None
        )
        self.attn_alpha = nn.Parameter(torch.tensor(0.2)) if use_phys_attn else None

        self.scale_head = (
            ConditionOnlyHeteroScaleHead(cdyn_dim=cdyn_dim, n_resp=n_resp, b_min=b_min)
            if use_hetero else None
        )

    def forward(
        self,
        U: torch.Tensor,
        D: torch.Tensor,
        C_dyn: torch.Tensor,
        h_tokens: Optional[torch.Tensor] = None,
        h_global: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        da = db = dc = None
        if self.fusion_mode == "hypernet" and self.hyper is not None and h_global is not None:
            da, db, dc = self.hyper(h_global)

        pred_ssm, s_last, aux = self.fast_ssm(U, da_tsfm=da, db_scale_tsfm=db, dc_tsfm=dc)
        pred = pred_ssm

        if self.fusion_mode == "concat" and self.concat_head is not None and h_global is not None:
            # 同样保留瞬态门控思路：避免稳态泄出非零项
            zero_mask = (D.abs().amax(dim=(1, 2)) > 0).to(D.dtype)
            pred = pred + self.concat_head(torch.cat([s_last, h_global], dim=1)) * zero_mask[:, None]

        if self.phys_attn is not None and self.attn_alpha is not None:
            pred_attn, aux_attn = self.phys_attn(D, C_dyn, h_tokens=h_tokens)
            pred = pred + self.attn_alpha * pred_attn
            aux.update({f"attn_{k}": v for k, v in aux_attn.items()})

        scale_b = self.scale_head(C_dyn) if self.scale_head is not None else None
        aux["s_last"] = s_last
        return pred, scale_b, aux
