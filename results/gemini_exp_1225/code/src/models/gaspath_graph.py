"""方案 C：气路物理站位有向因果图注意力（Gas-Path Causal Graph Attention）。

特色：
1. 18 节点 = W4 工况 + X_s14 物理传感器（严禁 X_v / T）；
2. 根据双转子涡扇气路截面站位（环境->Fan->LPC->HPC->Combustor->HPT->LPT）施加有向掩码；
3. 屏蔽已知共线代理对（Ps30↔P40, P15↔P21, T30↔Nc）防止平凡复制；
4. 引入站位热力距离可学习衰减偏置；
5. 同时输出 14 通道一致性残差与五部件（fan/LPC/HPC/HPT/LPT）异常定位分数！
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schema import COMPONENT_SENSORS, XS_NAMES, build_gaspath_dag_mask


class GasPathGraphLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dist_scale = nn.Parameter(torch.full((n_heads,), 0.2))
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        h: torch.Tensor,
        allow_mask: torch.Tensor,
        dist_mat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, d = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        # 站位热力距离偏置（距离越远权重适度衰减）
        logits = logits - F.softplus(self.dist_scale)[None, :, None, None] * dist_mat.abs()[None, None, :, :]
        logits = logits.masked_fill(~allow_mask[None, None, :, :], -1e4)
        attn = self.drop(logits.softmax(dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, d)
        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h, attn.detach()


class GasPathCausalGraphModel(nn.Module):
    """18 节点气路有向因果图注意力模型（重构 14 路物理传感器的 8 点特征末端值）。"""

    def __init__(
        self,
        fam: str = "DS02",
        mode: str = "strict_dag",
        feat_dim: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        extra_proxy_pairs: Sequence[Tuple[str, str]] = (),
        dropout: float = 0.05,
        rng_seed: int = 42,
    ) -> None:
        super().__init__()
        self.fam = fam
        self.mode = mode
        self.n_nodes = 18
        allow, dist = build_gaspath_dag_mask(fam, mode=mode, extra_proxy_pairs=extra_proxy_pairs, rng_seed=rng_seed)
        self.register_buffer("allow_mask", torch.from_numpy(allow))
        self.register_buffer("dist_mat", torch.from_numpy(dist))

        # 每个节点使用独立的输入线性嵌入（区分温度/压力/转速/燃油物理量纲）
        self.node_emb = nn.Parameter(torch.randn(1, self.n_nodes, d_model) * 0.05)
        self.feat_proj = nn.Linear(feat_dim, d_model)
        # 严格单层无残差泄漏重构：第 0 层强制屏蔽目标自身+代理，多层需用目标专属 Query 防止间接穿透!
        self.target_queries = nn.Parameter(torch.randn(1, 14, d_model) * 0.05)
        self.layers = nn.ModuleList([GasPathGraphLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.cross_norm_q = nn.LayerNorm(d_model)
        self.cross_norm_kv = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_v = nn.Linear(d_model, d_model, bias=False)
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.head = nn.Linear(d_model, 1)

        # 预先缓存各部件对应的 X_s 下标（用于部件级异常定位）
        xs_list = list(XS_NAMES)
        self.component_indices: Dict[str, List[int]] = {
            comp: [xs_list.index(s) for s in sens] for comp, sens in COMPONENT_SENSORS.items()
        }

    def forward(self, f_cond4: torch.Tensor, f_xs14: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            f_cond4: (B, 4, 8) 工况 8 点滞后差特征
            f_xs14:  (B, 14, 8) 物理传感器 8 点滞后差特征
        Returns:
            pred_end: (B, 14) 预测 14 路物理传感器末端标准化值（完全不经自身与代理穿透！）
        """
        b = f_xs14.size(0)
        x_all = torch.cat([f_cond4, f_xs14], dim=1)  # (B, 18, 8)
        # 为防止多层传播通过间接路径泄漏目标自身信息：
        # 前 n_layers 层仅作“特征编码”，最终预测严格通过传感器专属交叉注意力读取 allow_mask 允许的上游节点！
        # 注意：若 mode == strict_dag，上游节点自身也不含下游信息，故严格无穿透。
        h = self.feat_proj(x_all) + self.node_emb
        # 严格掩码下：传感器行在编码层仅看 station <= 自身且非自身/非代理
        enc_mask = self.allow_mask
        attns = []
        for layer in self.layers:
            h, att = layer(h, enc_mask, self.dist_mat)
            attns.append(att)

        # 最终严格交叉读出（Query 为无数据依赖的可学习目标令牌 -> 绝无自身残差泄漏！）
        q_in = self.cross_norm_q(self.target_queries.expand(b, -1, -1))
        kv_in = self.cross_norm_kv(h)
        q = self.cross_q(q_in).reshape(b, 14, self.n_heads, self.d_head).transpose(1, 2)
        k = self.cross_k(kv_in).reshape(b, 18, self.n_heads, self.d_head).transpose(1, 2)
        v = self.cross_v(kv_in).reshape(b, 18, self.n_heads, self.d_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        sensor_mask = self.allow_mask[4:, :]  # (14, 18)
        logits = logits.masked_fill(~sensor_mask[None, None, :, :], -1e4)
        cross_attn = logits.softmax(dim=-1)
        out = torch.matmul(cross_attn, v).transpose(1, 2).reshape(b, 14, -1)
        pred_end = self.head(out).squeeze(-1)  # (B, 14)

        return pred_end, {"cross_attn": cross_attn.detach(), "layer_attns": attns}

    def component_scores(self, abs_err_14: np.ndarray) -> Tuple[List[str], np.ndarray]:
        """按 5 个部件（fan/LPC/HPC/HPT/LPT）聚合通道标准化残差得分，返回部件名与 (N, 5) 分数矩阵。"""
        comps = list(self.component_indices.keys())
        cols = [abs_err_14[:, self.component_indices[c]].mean(axis=1) for c in comps]
        return comps, np.stack(cols, axis=1)


def extract_cond_8feat(u_norm: torch.Tensor) -> torch.Tensor:
    """从标准化工况窗口 U(B, 4, 128) 提取与 F_xs 同格式的 8 点滞后差特征 (B, 4, 8)。"""
    end = u_norm[:, :, -1:]
    lags = u_norm[:, :, [126, 125, 123, 119, 111, 95, 63]] - end
    return torch.cat([end, lags], dim=2)
