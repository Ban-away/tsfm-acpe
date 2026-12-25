"""严格防泄漏的因果趋势累积检测器：CMA / 滑窗 CMA / EWMA / Page-CUSUM。

全部状态严格按机组隔离、按时间因果推进（不使用任何未来点！）。
阈值严格仅在健康验证机组上按目标误报预算 fp100 <= budget 自动标定。
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd

from .metrics import evaluate_residuals_by_unit


def _order_unit_indices(info: np.ndarray, mask: np.ndarray) -> List[np.ndarray]:
    """按 (unit, cycle, end_offset) 严格因果排序每台机组索引。"""
    groups = []
    idx_all = np.flatnonzero(mask)
    for u in np.unique(info[idx_all, 1]):
        m = idx_all[info[idx_all, 1] == u]
        order = np.lexsort((info[m, 5], info[m, 2]))
        groups.append(m[order])
    return groups


def causal_cma(scores: np.ndarray, info: np.ndarray, window: int = 0) -> np.ndarray:
    """跨航班因果累积均值（window=0 为全历史累加；window>0 为最近 window 个判断点滑窗均值）。"""
    out = np.zeros_like(scores, dtype=np.float64)
    for part in (0, 1, 2):
        for g in _order_unit_indices(info, info[:, 0] == part):
            s = scores[g].astype(np.float64)
            cs = np.cumsum(s)
            if window <= 0:
                out[g] = cs / np.arange(1, len(s) + 1, dtype=np.float64)
            else:
                res = np.empty_like(s)
                for i in range(len(s)):
                    lo = max(0, i - window + 1)
                    cnt = i - lo + 1
                    res[i] = (cs[i] - (cs[lo - 1] if lo > 0 else 0.0)) / cnt
                out[g] = res
    return out


def causal_ewma(scores: np.ndarray, info: np.ndarray, lam: float = 0.05) -> np.ndarray:
    """跨航班因果指数加权移动平均。"""
    out = np.zeros_like(scores, dtype=np.float64)
    for part in (0, 1, 2):
        for g in _order_unit_indices(info, info[:, 0] == part):
            s = scores[g].astype(np.float64)
            e = np.empty_like(s)
            e[0] = s[0]
            for i in range(1, len(s)):
                e[i] = lam * s[i] + (1.0 - lam) * e[i - 1]
            out[g] = e
    return out


def causal_cusum(
    scores: np.ndarray,
    info: np.ndarray,
    va_mask: np.ndarray,
    kappa: float = 1.0,
) -> np.ndarray:
    """单侧 Page-CUSUM（针对渐变退化导致的持续正偏移），参考漂移 k 仅由健康验证集确定。"""
    mu_v = float(np.median(scores[va_mask]))
    sd_v = float(max(np.median(np.abs(scores[va_mask] - mu_v)) * 1.4826, 1e-6))
    k_ref = mu_v + kappa * sd_v

    out = np.zeros_like(scores, dtype=np.float64)
    for part in (0, 1, 2):
        for g in _order_unit_indices(info, info[:, 0] == part):
            s = scores[g].astype(np.float64)
            stat = np.empty_like(s)
            val = 0.0
            for i in range(len(s)):
                val = max(0.0, val + (s[i] - k_ref))
                stat[i] = val
            out[g] = stat
    return out


def calibrate_threshold_by_fp100_budget(
    trend_scores: np.ndarray,
    info: np.ndarray,
    va_mask: np.ndarray,
    fp100_budget: float = 1.0,
    consec_k: int = 3,
) -> float:
    """严格仅在健康验证机组上搜索满足 fp100 <= budget 的最低阈值（最大化检出灵敏度）。"""
    va_scores = trend_scores[va_mask]
    # 从高到低二分候选分位点，确保 fp100 <= budget
    qs = np.linspace(0.90, 0.9999, 200)
    cands = np.unique(np.quantile(va_scores, qs, method="higher"))
    va_groups = _order_unit_indices(info, va_mask)
    total_pts = max(int(va_mask.sum()), 1)

    for thr in cands:
        events = 0
        for g in va_groups:
            bad = trend_scores[g] > thr
            cyc = info[g, 2]
            if consec_k <= 1:
                act = bad
            else:
                act = np.zeros_like(bad, dtype=bool)
                ok = np.ones(len(bad) - consec_k + 1, dtype=bool)
                for j in range(consec_k):
                    ok &= bad[j : len(bad) - consec_k + 1 + j]
                ok &= (cyc[consec_k - 1 :] == cyc[: len(bad) - consec_k + 1])
                act[consec_k - 1 :] = ok
            events += int((act & (~np.r_[False, act[:-1]])).sum())
        if (events / total_pts) * 6000.0 <= fp100_budget:
            return float(thr)
    return float(np.quantile(va_scores, 0.999, method="higher"))


def evaluate_trend_suite(
    fam: str,
    base_method: str,
    seed: int,
    base_scores: np.ndarray,
    residuals: np.ndarray,
    info: np.ndarray,
    dyn: np.ndarray,
    secs: np.ndarray,
    half_early: np.ndarray,
    cma_windows: Sequence[int] = (0, 60, 180, 600),
    ewma_lambdas: Sequence[float] = (0.02, 0.05, 0.10, 0.20),
    cusum_kappas: Sequence[float] = (0.5, 1.0, 1.5),
    fp100_budgets: Sequence[float] = (0.5, 1.0, 2.0),
) -> pd.DataFrame:
    """在固定健康误报预算下批量评估单窗与全部因果趋势累积判据。"""
    va_mask = info[:, 0] == 1
    detectors: List[Tuple[str, np.ndarray]] = [("inst", base_scores)]
    for w in cma_windows:
        detectors.append((f"cma{w}", causal_cma(base_scores, info, window=w)))
    for lam in ewma_lambdas:
        detectors.append((f"ewma{lam}", causal_ewma(base_scores, info, lam=lam)))
    for kap in cusum_kappas:
        detectors.append((f"cusum{kap}", causal_cusum(base_scores, info, va_mask=va_mask, kappa=kap)))

    dfs = []
    for dname, tscore in detectors:
        for bgt in fp100_budgets:
            thr = calibrate_threshold_by_fp100_budget(tscore, info, va_mask, fp100_budget=bgt, consec_k=3)
            # 用预算标定阈值计算逐机组指标
            df = evaluate_residuals_by_unit(
                fam=fam,
                method=f"{base_method}__{dname}__b{bgt}",
                seed=seed,
                residuals=residuals,
                info=info,
                dyn=dyn,
                secs=secs,
                half_early=half_early,
                precomputed_score=tscore,
            )
            # 覆盖为 fp100_budget 标定阈值重新计次
            te_mask = info[:, 0] == 2
            hits_h_list, fp100_list, by10_list, clean10_list, hours_list = [], [], [], [], []
            for u in df["unit"].values:
                g = np.flatnonzero(te_mask & (info[:, 1] == u))
                a = info[g, 3] == 0
                h = ~a
                bad = tscore[g] > thr
                cyc = info[g, 2]
                act = np.zeros_like(bad, dtype=bool)
                ok = bad[2:] & bad[1:-1] & bad[:-2] & (cyc[2:] == cyc[:-2])
                act[2:] = ok
                ev = act & (~np.r_[False, act[:-1]])
                fh = float(secs[g][ev & a].min() / 3600.0) if (ev & a).any() else np.nan
                nh = int(ev[h].sum())
                hits_h_list.append(nh)
                fp100_list.append(float(ev[h].mean() * 6000.0) if h.any() else np.nan)
                by10_list.append(int(np.isfinite(fh) and fh <= 10.0))
                clean10_list.append(int(np.isfinite(fh) and fh <= 10.0 and nh == 0))
                hours_list.append(fh)
            df["thr"] = thr
            df["budget_fp100"] = bgt
            df["alarms_h"] = hits_h_list
            df["fp100"] = fp100_list
            df["by10"] = by10_list
            df["clean10"] = clean10_list
            df["hours"] = hours_list
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True)
