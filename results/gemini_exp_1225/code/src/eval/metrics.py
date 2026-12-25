"""双口径统一评估器：严格兼容冻结协议 (P1) 与论文主稿 50/50 口径 (P2)。

含：
- 健康误差 err / dynerr / lowerr；
- 异常分数：robust max(|e - median_va| / MAD_va)（支持可选仅条件异方差预缩放！）；
- P1: early = elapsed < 0.1, late = elapsed >= 0.1, 健康验证 P99 + 连续 3 点同航班；
- P2: 退化按采样点数 50%/50% 对半划分 (half_early vs half_late)；
- 离线排序工作点：TPR@FPR<=0.5%, 1%, 5%, 10%（显式标注为测试健康窗事后排序指标）；
- TRA 大极差组误报占比审计（直击论文 91.29% 痛点）；
- E3 部件级故障定位 Top-1 / Top-3 准确率（仅评估阶段读 T_eval_only！）。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


def roc_auc_fast(neg: np.ndarray, pos: np.ndarray) -> float:
    """精确 Mann-Whitney ROC-AUC（支持并列得分取 0.5）。"""
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    h = np.sort(neg)
    left = np.searchsorted(h, pos, side="left")
    right = np.searchsorted(h, pos, side="right")
    return float((left + right).mean() / (2.0 * len(neg)))


def tpr_at_fpr_cap(neg: np.ndarray, pos: np.ndarray, alpha: float) -> float:
    """离线排序指标：在测试健康窗 FPR<=alpha 条件下的最大检出率。"""
    n0 = len(neg)
    if n0 == 0 or len(pos) == 0:
        return float("nan")
    s_sorted = np.sort(neg)
    idx = min(n0 - 1, max(0, n0 - int(np.floor(alpha * n0)) - 1))
    thr = s_sorted[idx]
    return float((pos > thr).mean())


def robust_score(
    residuals: np.ndarray,
    va_mask: np.ndarray,
    scale_b: Optional[np.ndarray] = None,
) -> np.ndarray:
    """计算窗口级异常分数（支持可选仅条件异方差预缩放 e / b(c_dyn)）。"""
    e = np.asarray(residuals, dtype=np.float64)
    if scale_b is not None:
        b = np.maximum(np.asarray(scale_b, dtype=np.float64), 1e-4)
        e = e / b
    med = np.median(e[va_mask], axis=0)
    a = e - med
    mad = np.maximum(np.median(np.abs(a[va_mask]), axis=0), 1e-7)
    return np.abs(a / mad).max(axis=1)


def trigger_consec(scores: np.ndarray, cycles: np.ndarray, thr: float, k: int = 3) -> np.ndarray:
    """同航班连续 k 点越限上升沿触发（航班边界自动清零）。"""
    bad = scores > thr
    if k <= 1:
        active = bad
    else:
        active = np.zeros_like(bad, dtype=bool)
        ok = np.ones(len(bad) - k + 1, dtype=bool)
        for j in range(k):
            ok &= bad[j : len(bad) - k + 1 + j]
        ok &= (cycles[k - 1 :] == cycles[: len(bad) - k + 1])
        active[k - 1 :] = ok
    prev = np.r_[False, active[:-1]]
    return active & (~prev)


def evaluate_residuals_by_unit(
    fam: str,
    method: str,
    seed: int,
    residuals: np.ndarray,
    info: np.ndarray,
    dyn: np.ndarray,
    secs: np.ndarray,
    half_early: np.ndarray,
    scale_b: Optional[np.ndarray] = None,
    val_quantile: float = 0.99,
    consec_k: int = 3,
    early_cut: float = 0.10,
    fpr_caps: Sequence[float] = (0.005, 0.01, 0.05, 0.10),
    precomputed_score: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """逐测试机组计算完整双口径指标表。"""
    assert np.isfinite(residuals).all(), f"{fam}/{method} 残差含 NaN/Inf"
    va_mask = info[:, 0] == 1
    te_mask = info[:, 0] == 2
    assert not np.any(va_mask & (info[:, 3] == 0)), "验证集含退化样本!"

    if precomputed_score is not None:
        scores = np.asarray(precomputed_score, dtype=np.float64)
    else:
        scores = robust_score(residuals, va_mask, scale_b=scale_b)

    thr = float(np.quantile(scores[va_mask], val_quantile, method="higher"))
    abs_err = np.abs(residuals).mean(axis=1)
    y_deg = info[:, 3] == 0

    rows: List[Dict[str, object]] = []
    for u in np.unique(info[te_mask, 1]):
        g = np.flatnonzero(te_mask & (info[:, 1] == u))
        q = info[g]
        a = y_deg[g]
        h = ~a
        d = dyn[g]
        v = scores[g]
        ts = secs[g]
        er = abs_err[g]
        early_p1 = a & (q[:, 4] < early_cut)
        late_p1 = a & (q[:, 4] >= early_cut)
        early_p2 = a & half_early[g]
        late_p2 = a & (~half_early[g])

        bad = v > thr
        hits = trigger_consec(v, q[:, 2], thr, k=consec_k)
        first_h = float(ts[hits & a].min() / 3600.0) if (hits & a).any() else float("nan")
        fp_total = int(bad[h].sum())
        fp_dyn = int(bad[h & d].sum())

        row: Dict[str, object] = {
            "family": fam,
            "method": method,
            "seed": int(seed),
            "unit": int(u),
            "err": float(er[h].mean()) if h.any() else np.nan,
            "dynerr": float(er[h & d].mean()) if (h & d).any() else np.nan,
            "lowerr": float(er[h & (~d)].mean()) if (h & (~d)).any() else np.nan,
            "auc_full": roc_auc_fast(v[h], v[a]),
            "earlyauc_p1": roc_auc_fast(v[h], v[early_p1]),
            "lateauc_p1": roc_auc_fast(v[h], v[late_p1]),
            "earlyauc_p2": roc_auc_fast(v[h], v[early_p2]),
            "lateauc_p2": roc_auc_fast(np.r_[v[h], v[early_p2]], v[late_p2]),
            "dynauc": roc_auc_fast(v[h & d], v[a & d]),
            "fpr": float(bad[h].mean()) if h.any() else np.nan,
            "dynfpr": float(bad[h & d].mean()) if (h & d).any() else np.nan,
            "dyn_fp_share": float(fp_dyn / fp_total) if fp_total > 0 else np.nan,
            "dyn_win_share": float((h & d).sum() / h.sum()) if h.any() else np.nan,
            "alarms_h": int(hits[h].sum()),
            "fp100": float(hits[h].mean() * 6000.0) if h.any() else np.nan,
            "by10": int(np.isfinite(first_h) and first_h <= 10.0),
            "by20": int(np.isfinite(first_h) and first_h <= 20.0),
            "clean10": int(np.isfinite(first_h) and first_h <= 10.0 and hits[h].sum() == 0),
            "hit": int(np.isfinite(first_h)),
            "hours": first_h,
            "thr": thr,
            "healthy_n": int(h.sum()),
        }
        for alpha in fpr_caps:
            tag = str(alpha * 100.0).replace(".", "p").rstrip("0").rstrip("p")
            row[f"tpr_early_p1_fpr{tag}"] = tpr_at_fpr_cap(v[h], v[early_p1], alpha)
            row[f"tpr_late_p2_fpr{tag}"] = tpr_at_fpr_cap(v[h], v[late_p2], alpha)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_seed_then_unit(df_unit: pd.DataFrame) -> pd.DataFrame:
    """严格遵守两级等权汇总：先按 (family, method, unit) 对种子求均值，再对机组求等权均值。"""
    per_unit = df_unit.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    return per_unit.drop(columns=["unit", "seed"], errors="ignore").groupby(["family", "method"], as_index=False).mean(numeric_only=True)


def evaluate_component_localization(
    comp_names: Sequence[str],
    comp_scores: np.ndarray,
    t_eval_only: np.ndarray,
    info: np.ndarray,
) -> Dict[str, float]:
    """E3 专用：评估部件级定位 Top-1 / Top-3 准确率（仅评估阶段读真值 T10）。

    T_var 顺序假设为标准 10 列：[fan_eff, fan_flow, LPC_eff, LPC_flow, HPC_eff, HPC_flow, HPT_eff, HPT_flow, LPT_eff, LPT_flow]。
    """
    te_deg = (info[:, 0] == 2) & (info[:, 3] == 0)
    if not te_deg.any():
        return {"top1": np.nan, "top3": np.nan, "n_deg_windows": 0}
    comp_map = {"fan": (0, 1), "LPC": (2, 3), "HPC": (4, 5), "HPT": (6, 7), "LPT": (8, 9)}
    true_sev = np.stack([np.abs(t_eval_only[te_deg][:, comp_map[c]]).max(axis=1) for c in comp_names], axis=1)
    active = true_sev.max(axis=1) > 1e-6
    if not active.any():
        return {"top1": np.nan, "top3": np.nan, "n_deg_windows": 0}
    true_top = np.argmax(true_sev[active], axis=1)
    pred_rank = np.argsort(-comp_scores[te_deg][active], axis=1)
    top1 = float((pred_rank[:, 0] == true_top).mean())
    top3 = float(np.any(pred_rank[:, :3] == true_top[:, None], axis=1).mean())
    return {"top1": top1, "top3": top3, "n_deg_windows": int(active.sum())}
