# -*- coding: utf-8 -*-
"""指标库（口径以 ADR-0001 / docx §四(三) 为准）。

AUC 三口径：逐窗（附录参考）、滚动均值主口径（roll_win=100）、cycle 级聚合。
FAR 三口径：post_warmup_qh（pilot 旧口径，回归用）、first_n_cycles（修正口径健康基线，机内=in-sample 机制检验）、
            cross_unit_first_n（calib 机阈值 → holdout 前 3 周期，交换性外推检验，E00b 主口径）。
早期退化检出率：pre_t_s_early_deg 段超阈率（单列指标，不计入 FAR——ADR-0001）。
onset 双指标：onset 提前量（变点 vs 退化 onset cycle）与 t_s 确认延迟（变点 vs 官方 t_s），分报不合并。
"""
import numpy as np


def auc(y, s):
    y = np.asarray(y).astype(bool)
    if len(np.unique(y)) < 2:
        return float("nan")
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def rolling_mean(s, win):
    import pandas as pd
    return pd.Series(s).rolling(win, min_periods=1).mean().to_numpy()


def auc_bundle(scores, rows_global, t_s_row, eol_row, roll_win=100, late_frac=0.5,
               cyc_at=None, t_s_cycle=None):
    """一口径三 AUC（全段/后期），后期 = rows >= t_s_row + late_frac*(eol_row - t_s_row)（pilot 定义）。"""
    y = rows_global >= t_s_row
    y_late = rows_global >= (t_s_row + late_frac * (eol_row - t_s_row))
    out = {
        "auc_win_full": auc(y, scores), "auc_win_late": auc(y_late, scores),
    }
    r = rolling_mean(scores, roll_win)
    out["auc_roll_full"] = auc(y, r)
    out["auc_roll_late"] = auc(y_late, r)
    if cyc_at is not None and t_s_cycle is not None:
        import pandas as pd
        per_cyc = pd.Series(scores).groupby(cyc_at).mean()
        yc = per_cyc.index.to_numpy() >= t_s_cycle
        out["auc_cycle"] = auc(yc, per_cyc.to_numpy())
    return out


def far_rate(scores, thr, mask):
    m = np.asarray(mask, bool)
    if m.sum() == 0:
        return float("nan"), 0
    return float((scores[m] > thr).mean()), int(m.sum())


def coverage(scores, thr, mask):
    f, n = far_rate(scores, thr, mask)
    return (1.0 - f) if n else float("nan"), n


def onset_metrics(cp_cycle0, t_s_cycle0, onset_cycle0=1):
    """变点（0-based cycle）双指标：onset 提前量 = cp − onset_cycle；t_s 延迟 = cp − t_s（负=早于 t_s）。"""
    if cp_cycle0 is None:
        return dict(cp_cycle=None, onset_lead=None, ts_delay=None)
    return dict(cp_cycle=int(cp_cycle0),
                onset_lead=int(cp_cycle0 - onset_cycle0),
                ts_delay=int(cp_cycle0 - t_s_cycle0) if t_s_cycle0 is not None else None)


def mannwhitney(a, b):
    """Petrobras 三段序关系检验（手册 §7.4：test 段中位数应 > normal 段，p<0.01）。"""
    from scipy.stats import mannwhitneyu
    stat, p = mannwhitneyu(a, b, alternative="greater")
    return dict(stat=float(stat), p=float(p), median_a=float(np.median(a)), median_b=float(np.median(b)))
