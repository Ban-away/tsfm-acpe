"""方案 F：In-Context 健康记忆检索增强与个体零偏对齐模块。

包含两条可严格对照的路径：
1. kNN 同工况健康记忆库（仅使用目标机组投运初期前 K_f 个健康航班，严禁触碰退化航班！）：
   使用 Nadaraya-Watson 核加权计算个体零偏修正 Δr_u(t) = Σ w_k * e_k；
2. 必配随机检索负对照（random_control=True）：验证增益来自“同工况相似记忆”而非简单均值平移！
3. Chronos-2 原生 Group Attention ICL 包装器接口（在支持跨序列组注意力的骨干上把 K 条健康参考作为上下文序列）。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch


class HealthyMemoryBank:
    """单机组健康记忆库：按 [alt, Mach, T2, TRA/N1_target, range60] 检索相似健康工况。"""

    def __init__(
        self,
        keys: np.ndarray,
        residuals: np.ndarray,
        key_weights: Optional[np.ndarray] = None,
        temperature: float = 1.0,
    ) -> None:
        self.keys = np.asarray(keys, dtype=np.float64)            # (M, d_k)
        self.residuals = np.asarray(residuals, dtype=np.float64)  # (M, 5)
        self.temperature = float(temperature)
        self.mu = self.keys.mean(axis=0)
        self.sd = self.keys.std(axis=0) + 1e-6
        w = np.ones(self.keys.shape[1], dtype=np.float64) if key_weights is None else np.asarray(key_weights, dtype=np.float64)
        self.w = w
        self.keys_z = ((self.keys - self.mu) / self.sd) * self.w

    def query_correction(
        self,
        query_keys: np.ndarray,
        top_k: int = 8,
        random_control: bool = False,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (个体零偏修正 (Q, 5), 检索平均距离 (Q,))。"""
        q = np.asarray(query_keys, dtype=np.float64)
        qz = ((q - self.mu) / self.sd) * self.w
        k = min(top_k, len(self.keys_z))

        if random_control:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, len(self.keys_z), size=(len(q), k))
            corr = self.residuals[idx].mean(axis=1)
            dist = np.full(len(q), np.nan, dtype=np.float64)
            return corr.astype(np.float32), dist

        # 分块计算欧氏距离（防大测试集爆内存）
        corr = np.zeros((len(q), self.residuals.shape[1]), dtype=np.float64)
        avg_d = np.zeros(len(q), dtype=np.float64)
        for i in range(0, len(q), 512):
            qb = qz[i : i + 512]
            d2 = ((qb[:, None, :] - self.keys_z[None, :, :]) ** 2).sum(axis=-1)  # (Qb, M)
            nn_idx = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            nn_d = np.sqrt(np.take_along_axis(d2, nn_idx, axis=1))
            logits = -nn_d / max(self.temperature, 1e-4)
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True) + 1e-12
            corr[i : i + 512] = np.einsum("qk,qkc->qc", w, self.residuals[nn_idx])
            avg_d[i : i + 512] = nn_d.mean(axis=1)
        return corr.astype(np.float32), avg_d


def apply_unit_icl_correction(
    residuals: np.ndarray,
    info: np.ndarray,
    c_dyn: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    healthy_flights_per_unit: int = 5,
    top_k: int = 8,
    temperature: float = 1.0,
    random_control: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """对每台测试机组仅用其前 healthy_flights_per_unit 个健康航班做 ICL 零偏对齐。

    重要防泄漏：验证集同样按前 K_f 个健康航班构建记忆库（或留一航班交叉校验），绝不触碰退化航班！
    """
    # 检索键：[u_end(4), range60(4)] -> C_dyn 的前 4 列和 [-8:-4] 列
    key_cols = list(range(4)) + list(range(48, 52))
    out = residuals.copy().astype(np.float32)
    n_units_used = 0
    for mask in (va_mask, te_mask):
        idx_all = np.flatnonzero(mask)
        for u in np.unique(info[idx_all, 1]):
            u_idx = idx_all[info[idx_all, 1] == u]
            h_idx = u_idx[info[u_idx, 3] == 1]
            h_cycs = sorted(np.unique(info[h_idx, 2]))[:healthy_flights_per_unit]
            mem_idx = h_idx[np.isin(info[h_idx, 2], h_cycs)]
            if len(mem_idx) < 2:
                continue
            bank = HealthyMemoryBank(
                keys=c_dyn[mem_idx][:, key_cols],
                residuals=residuals[mem_idx],
                temperature=temperature,
            )
            corr, _ = bank.query_correction(
                c_dyn[u_idx][:, key_cols], top_k=top_k, random_control=random_control, seed=seed + int(u)
            )
            out[u_idx] = residuals[u_idx] - corr
            n_units_used += 1
    return out, {"n_units_aligned": n_units_used}


@torch.no_grad()
def chronos2_icl_group_score(
    backbone,
    target_u: torch.Tensor,
    ref_u_bank: torch.Tensor,
) -> torch.Tensor:
    """Chronos-2 原生 Group Attention 上下文对比接口（将 K 条同工况健康轨迹作为同组序列输入）。

    Args:
        backbone:   已加载的 Chronos2 模型
        target_u:   (B, 4, 128) 待检测窗口
        ref_u_bank: (B, K, 4, 128) 检索到的 K 段同工况健康参考轨迹
    Returns:
        rel_disc:   (B,) 相对上下文表征余弦偏离分数（呼应 TimeRCD 相对上下文差异思想）
    """
    b, k, c, t = ref_u_bank.shape
    seq = torch.cat([target_u[:, None, :, :], ref_u_bank], dim=1)  # (B, K+1, 4, 128)
    flat = seq.reshape(b * (k + 1) * c, t)
    # 同一窗口及其 K 条健康参考共用组号（跨序列 Group Attention 直接完成比对！）
    gid = torch.arange(b * c, device=target_u.device).view(b, 1, c).expand(b, k + 1, c).reshape(-1)
    h = backbone.encode(context=flat, group_ids=gid, num_output_patches=1)[0].last_hidden_state
    h_pool = h[:, :8].mean(dim=1).reshape(b, k + 1, c, -1).mean(dim=2)  # (B, K+1, D)
    tgt = torch.nn.functional.normalize(h_pool[:, 0, :], dim=-1)
    refs = torch.nn.functional.normalize(h_pool[:, 1:, :].mean(dim=1), dim=-1)
    return 1.0 - (tgt * refs).sum(dim=-1)
