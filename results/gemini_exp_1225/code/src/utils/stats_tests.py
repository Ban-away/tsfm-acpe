"""严格统计学检验：以机组/子集为独立单位的配对 Wilcoxon、置换检验、Bootstrap CI 与 Holm-Bonferroni 校正。"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats


def paired_permutation_pvalue(diff: np.ndarray, n_perm: int = 10000, seed: int = 42) -> float:
    """精确或蒙特卡洛双侧配对符号翻转置换检验。"""
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 1.0
    obs = abs(d.mean())
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm_means = np.abs((signs * d[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs - 1e-15) + 1) / (n_perm + 1))


def bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1.0 - alpha / 2))
    return lo, hi


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm-Bonferroni 逐步多重比较校正。"""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def compare_paired(
    a: Sequence[float],
    b: Sequence[float],
    higher_is_better: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """比较候选方法 a 与基线 b（按独立机组或子集逐一配对）。"""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(xb)
    d = (xa[mask] - xb[mask]) if higher_is_better else (xb[mask] - xa[mask])
    n = int(len(d))
    if n == 0:
        return {"n": 0, "mean_gain": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_perm": 1.0, "p_wilcoxon": 1.0, "w": 0, "t": 0, "l": 0}
    p_perm = paired_permutation_pvalue(d, seed=seed)
    try:
        p_wil = float(stats.wilcoxon(d, zero_method="wilcox").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p_wil = 1.0
    lo, hi = bootstrap_ci(d, seed=seed)
    return {
        "n": n,
        "mean_gain": float(d.mean()),
        "median_gain": float(np.median(d)),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_perm": p_perm,
        "p_wilcoxon": p_wil,
        "w": int(np.sum(d > 1e-12)),
        "t": int(np.sum(np.abs(d) <= 1e-12)),
        "l": int(np.sum(d < -1e-12)),
    }
