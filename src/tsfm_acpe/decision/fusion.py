# -*- coding: utf-8 -*-
"""双判据合流（docx §三(三)）：越线单窗候选 → M 窗 N 次确认持续踩线 → 与变点确认取交集定"异常"。

pilot episode 逻辑逐行等价移植（连续报警段 >= min_episode 窗；行空间与 t_s_row/eol_row 求交）。
"""
import numpy as np


def persist_confirm(alarms, M, N):
    """因果滑窗计数：第 i 窗确认 = alarms[i-M+1..i] 中 True 数 >= N（cumsum 向量化）。"""
    n = len(alarms)
    c = np.concatenate([[0], np.cumsum(alarms.astype(np.int64))])
    out = np.zeros(n, bool)
    if n >= M:
        out[M - 1:] = (c[M:] - c[:-M]) >= N
    else:  # 序列短于 M：用可得全窗
        out[:] = c[1:] >= N
    return out


def fuse_anomaly(cp_idx, persist):
    """异常 = 变点确认 ∧ 持续踩线（docx：'变点确认且最近 M 窗踩线达 N 次'）。"""
    n = len(persist)
    anom = persist.copy()
    if cp_idx is None:
        return np.zeros(n, bool)
    mask = np.zeros(n, bool)
    mask[cp_idx:] = True
    return anom & mask


def episodes_from(alarms, min_episode=2):
    """连续 True 段（窗 idx 空间，[start, end)），长度 >= min_episode（pilot 等价）。"""
    eps, st = [], None
    for i, a in enumerate(alarms):
        if a and st is None:
            st = i
        if not a and st is not None:
            if i - st >= min_episode:
                eps.append((st, i))
            st = None
    if st is not None and len(alarms) - st >= min_episode:
        eps.append((st, len(alarms)))
    return eps


def classify_episodes(eps_win, rows, first_row, t_s_row, eol_row):
    """窗 idx episode → 全局行区间 → hits（与 [t_s_row, eol_row] 相交）/ false_early（止于 t_s_row 前）/延迟行。

    注意（ADR-0001）：false_early 在连续退化数据上 ≠ 真误报——其中 pre-t_s 段命中属"早期退化检出"，
    评估时须与 first_n_cycles 基线 FAR 分开报告。
    """
    re_ = [(rows[a] + first_row, rows[b - 1] + first_row) for a, b in eps_win]
    hit = [e for e in re_ if e[0] <= eol_row and e[1] >= t_s_row]
    false_early = [e for e in re_ if e[1] < t_s_row]
    delay_rows = hit[0][0] - t_s_row if hit else None
    return dict(episodes=re_, n_episodes=len(re_), hits=hit, detected=len(hit) > 0,
                false_early=false_early, n_false_early=len(false_early), delay_rows=delay_rows)
