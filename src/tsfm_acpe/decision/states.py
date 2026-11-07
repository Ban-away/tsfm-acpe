# -*- coding: utf-8 -*-
"""四级状态机 + 责任通道归因（docx §三(三)）。

健康   = 分数未越线 且 CUSUM 无累积（g==0）
亚健康 = 偶发越线（未达 M窗N次确认）、或 CUSUM 已累积（含已达宣告线 h 的预警态、尚未满足踩线确认）
异常   = 变点确认（g 首越 h 之后）且最近 M 窗踩线达 N 次
故障   = 持续踩线 且 CUSUM 越过更高宣告阈 h₂（离线评估以官方 t_s 为对照标签）
"""
import numpy as np


def four_levels(line_cross, g_trace, cp_idx, cp2_idx, persist_conf):
    """逐窗四级 0–3。line_cross/persist_conf: bool(n)；g_trace: float(n)；cp/cp2: idx|None。"""
    n = len(line_cross)
    lvl = np.zeros(n, np.int8)
    lvl[(g_trace > 0) | line_cross] = 1                       # 亚健康
    if cp_idx is not None:
        warn = np.zeros(n, bool)
        warn[cp_idx:] = True                                  # 预警态 ⊂ 亚健康（未确认踩线时）
        lvl[warn & ~persist_conf] = 1
        anom = warn & persist_conf                            # 异常 = 变点确认 ∧ 持续踩线
        lvl[anom] = 2
        if cp2_idx is not None:
            fault = persist_conf & (np.arange(n) >= cp2_idx)  # 故障 = 持续踩线 ∧ g 越过 h₂
            lvl[fault] = 3
    return lvl


def attribute_channels(per_ch, alarms, channel_names, topk=3):
    """责任通道归因：报警窗上逐通道超出分的均值排序 → top-k（docx：'并附责任通道归因'）。"""
    if not np.any(alarms):
        return []
    sub = per_ch[alarms]
    mean_exc = sub.mean(axis=0)
    order = np.argsort(mean_exc)[::-1][:topk]
    return [(channel_names[i], float(mean_exc[i])) for i in order if mean_exc[i] > 0]
