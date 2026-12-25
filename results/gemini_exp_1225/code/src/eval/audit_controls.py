"""机龄混淆负对照审计、双约束受控配对检查与 TRA 极差误报归因。"""
from __future__ import annotations

from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats

from .metrics import roc_auc_fast


def _partial_spearman(x: np.ndarray, y: np.ndarray, covs: np.ndarray) -> float:
    """剔除 covs（一次/二次机龄与航班序号）线性影响后的秩偏相关（Spearman）。"""
    m = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(covs), axis=1)
    if m.sum() < 10:
        return float("nan")
    rx = stats.rankdata(x[m])
    ry = stats.rankdata(y[m])
    rc = np.column_stack([np.ones(m.sum()), *[stats.rankdata(covs[m, j]) for j in range(covs.shape[1])]])
    bx, *_ = np.linalg.lstsq(rc, rx, rcond=None)
    by, *_ = np.linalg.lstsq(rc, ry, rcond=None)
    ex = rx - rc @ bx
    ey = ry - rc @ by
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(ex, ey).statistic)


def run_age_negative_controls(
    fam: str,
    method: str,
    scores: np.ndarray,
    info: np.ndarray,
    secs: np.ndarray,
    early_cut: float = 0.10,
) -> Dict[str, object]:
    """输出完整机龄负对照：time-only AUC、flight-only AUC、健康段相关性、早段扣时间偏相关、双约束受控配对数。"""
    te = info[:, 0] == 2
    deg = info[:, 3] == 0
    healthy = ~deg

    time_aucs, flt_aucs, h_age_corr, early_pcorr = [], [], [], []
    # 构建每台测试机组的单调累计运行小时代理
    cum_hours = np.zeros(len(info), dtype=np.float64)
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u))
        order = np.lexsort((info[g, 5], info[g, 2]))
        g = g[order]
        cum_hours[g] = np.arange(len(g), dtype=np.float64) * 60.0 / 3600.0
        cyc = info[g, 2]
        a = deg[g]
        h = ~a
        early = a & (info[g, 4] < early_cut)
        if h.any() and early.any():
            time_aucs.append(roc_auc_fast(cum_hours[g][h], cum_hours[g][early]))
            flt_aucs.append(roc_auc_fast(cyc[h], cyc[early]))
            # 健康期 score vs 机龄
            if np.std(scores[g][h]) > 1e-12 and np.std(cum_hours[g][h]) > 1e-12:
                h_age_corr.append(float(stats.spearmanr(scores[g][h], cum_hours[g][h]).statistic))
            # 健康期 + 早期 扣除 age, age^2, cycle, cycle^2 后与退化标签的偏 Spearman
            sel = h | early
            cov = np.column_stack([
                cum_hours[g][sel], cum_hours[g][sel] ** 2,
                cyc[sel], cyc[sel] ** 2,
            ])
            early_pcorr.append(_partial_spearman(scores[g][sel], a[sel].astype(float), cov))

    # 双约束跨机组受控配对计数（同 cycle 且累计小时差 <= 2h）
    te_idx = np.flatnonzero(te)
    h_idx = te_idx[healthy[te_idx]]
    e_idx = te_idx[deg[te_idx] & (info[te_idx, 4] < early_cut)]
    matched_pairs = 0
    if len(h_idx) > 0 and len(e_idx) > 0:
        for c in np.intersect1d(np.unique(info[h_idx, 2]), np.unique(info[e_idx, 2])):
            hc = h_idx[info[h_idx, 2] == c]
            ec = e_idx[info[e_idx, 2] == c]
            for ei in ec:
                # 不同机组、累计时间差 <= 2h
                cond = (info[hc, 1] != info[ei, 1]) & (np.abs(cum_hours[hc] - cum_hours[ei]) <= 2.0)
                matched_pairs += int(cond.sum())

    return {
        "family": fam,
        "method": method,
        "time_only_early_auc": float(np.nanmean(time_aucs)) if time_aucs else np.nan,
        "flight_only_early_auc": float(np.nanmean(flt_aucs)) if flt_aucs else np.nan,
        "healthy_score_age_spearman": float(np.nanmean(h_age_corr)) if h_age_corr else np.nan,
        "early_partial_spearman_given_age": float(np.nanmean(early_pcorr)) if early_pcorr else np.nan,
        "dual_matched_pair_count": int(matched_pairs),
    }


def tra_range_fp_audit(df_unit: pd.DataFrame) -> pd.DataFrame:
    """汇总大极差组占健康测试窗口比例 vs 集中了多少误报比例（对照论文 22.90% vs 91.29%）。"""
    cols = ["family", "method", "fpr", "dynfpr", "dyn_win_share", "dyn_fp_share"]
    present = [c for c in cols if c in df_unit.columns]
    return df_unit[present].groupby(["family", "method"], as_index=False).mean(numeric_only=True)
