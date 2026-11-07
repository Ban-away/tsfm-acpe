# -*- coding: utf-8 -*-
"""窗口化与掩码：窗口末端索引、评估段掩码、准健康掩码、npz 缓存。

窗口约定（pilot 逐行等价）：win_t = arange(W-1, T-H-1, stride)；预测/评估行 = win_t + 1；
Q 支路评分使用窗末行 X[win_t]（pilot score_q 行为，E03 网格另测 window_mean 变体）。
"""
import hashlib
import json
import os
import numpy as np


def window_ends(T, W, H, stride):
    """pilot 公式：wt = np.arange(W - 1, T - H - 1, stride)"""
    return np.arange(W - 1, T - H - 1, stride)


def qh_mask_from_T(cyc, hs, Tmat, deg_cols, thr=-0.001):
    """准健康行掩码（pilot qh_mask）：hs==1 且该 cycle 退化列均值 > thr。"""
    if Tmat is None or hs is None:
        return np.ones(len(cyc), bool)
    deg = np.array(sorted(deg_cols), dtype=int)
    per_row = Tmat[:, deg].min(axis=1) if len(deg) else Tmat.min(axis=1)
    import pandas as pd
    cyc_mean = pd.Series(per_row).groupby(cyc).mean()
    good = set(cyc_mean[cyc_mean.values > thr].index.tolist())
    goodset = np.isin(cyc, list(good))
    return (hs == 1) & goodset


def build_masks(n_win, win_rows, cyc_at, t_s_cycle, cfg, qh_rows=None):
    """评估/校准段掩码集合（窗级 bool）。

    win_rows: 每窗对应全局行号（win_t+1）；cyc_at: 每窗 cycle；qh_rows: 每窗准健康 bool（可 None）。
    - early_w        前 cfg.q.early_w 窗（pilot 校准/参考段）
    - first_n_cycles 前 N 周期（N=cfg.eval.far_baseline_cycles；docx 修正口径健康基线）
    - post_warmup_qh 越过 early_w 且 cyc < t_s（pilot 旧 FAR 口径）
    - quasi_healthy  cyc < t_s（z 线校准段，docx：准健康段）
    - pre_t_s_early_deg  前 N 周期之后且 cyc < t_s（“早期退化检出率”单独指标段，ADR-0001）
    - post_t_s       cyc >= t_s（退化段）
    """
    n_cyc = cfg["eval"]["far_baseline_cycles"]
    idx = np.arange(n_win)
    m = {}
    m["early_w"] = idx < min(cfg["q"]["early_w"], n_win)
    m["first_n_cycles"] = cyc_at < min(n_cyc, t_s_cycle if t_s_cycle > 0 else n_cyc)
    m["quasi_healthy"] = cyc_at < t_s_cycle if qh_rows is None else ((cyc_at < t_s_cycle) & qh_rows)
    m["post_warmup_qh"] = (~m["early_w"]) & m["quasi_healthy"]
    m["pre_t_s_early_deg"] = (~m["first_n_cycles"]) & m["quasi_healthy"]
    m["post_t_s"] = cyc_at >= t_s_cycle
    return m


def cache_key(dataset, unit, stride, cfg_sections):
    blob = json.dumps(cfg_sections, sort_keys=True, ensure_ascii=False, default=str)
    h = hashlib.md5(blob.encode("utf-8")).hexdigest()[:8]
    return f"{dataset}_u{unit}_st{stride}_{h}"


def save_cache(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_cache(path):
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
