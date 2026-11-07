# -*- coding: utf-8 -*-
"""共形阈值（docx §三(三)；pilot Q_u = np.quantile(early, 1-α) 的一般化）。

校准段选择（cfg.calib）：
  s 红线：early_w（pilot 口径，回归用）| first_n_cycles（docx 修正口径：前 3 周期近似零退化段）
  z 红线：quasi_healthy（docx：准健康段；L 支路对渐变盲区 → z 在 pre-t_s 段分布平稳，交换性成立）
校准来源：self=机内 | cross=calib 机组合并（E00b 交换性外推检验）
保证语义：新健康窗分数与校准集同机制产生（交换性）→ 排序名次均匀 → 越线概率 ≤ α；
          交换性失效段（含早期退化的准健康段）不适用——这正是 ADR-0001 口径修正的根据。
"""
import numpy as np


def segment_for(branch, masks, cfg):
    """按配置取校准段掩码。branch ∈ {"s","z"}"""
    cal = cfg["calib"]
    if branch == "s":
        if cal["s_segment"] == "first_n_cycles":
            return masks["first_n_cycles"]
        return masks["early_w"]
    if branch == "z":
        return masks["quasi_healthy"]
    raise ValueError(branch)


def fit_threshold(scores, mask, alpha):
    """(1−α) 经验分位阈值（pilot 公式：np.quantile(cal_scores, 1-ALPHA)）。"""
    cal = scores[mask]
    if len(cal) < 20:
        raise ValueError(f"校准段样本过少（{len(cal)}<20），阈值不可靠")
    return float(np.quantile(cal, 1.0 - alpha)), len(cal)
