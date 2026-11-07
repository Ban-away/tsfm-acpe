# -*- coding: utf-8 -*-
"""单边上行 CUSUM（docx §三(三)；pilot v4c 实现 + k 正分位修正 + h₂ 双阈）。

g ← max(0, g + s − μ₀ − k)；g > h 宣布变点（预警/检出）；g > h₂ (h₂>h) 进入故障级候选。
死区 k（ADR-0002）：k_mode="percentile" → k = 早期分数正分位（拟 90，detrend 后低分位为负会致
死区失效——pilot v4b/v4c 实测教训）；k_mode="sigma" → k = c·σ₀（旧法，仅回归对照）。
斜坡延迟 ≈ √(2h/δ)（docx 公式）；k≤0 时如实置 k_nonpositive 标志（不静默修正，交调参轮定性）。
"""
import numpy as np


def fit_params(early_scores, cfg):
    cus = cfg["cusum"]
    mu0 = float(np.mean(early_scores))
    sd0 = float(np.std(early_scores)) + 1e-8
    if cus["k_mode"] == "percentile":
        k = float(np.percentile(early_scores, cus["k_percentile"]))
    elif cus["k_mode"] == "sigma":
        k = float(cus.get("k_sigma", 0.5) * sd0)
    else:
        raise ValueError(f"未知 k_mode: {cus['k_mode']}")
    return dict(mu0=mu0, sd0=sd0, k=k, h=float(cus["h_sigma"]) * sd0, h2=float(cus["h2_sigma"]) * sd0,
                k_nonpositive=bool(k <= 0), k_mode=cus["k_mode"], k_percentile=cus.get("k_percentile"))


def run_cusum(scores, params):
    """返回 dict(g 全轨迹, cp 首越 h 窗 idx|None, cp2 首越 h₂ 窗 idx|None)。"""
    mu0, k, h, h2 = params["mu0"], params["k"], params["h"], params["h2"]
    g = np.zeros(len(scores))
    acc, cp, cp2 = 0.0, None, None
    for i, s in enumerate(scores):
        acc = max(0.0, acc + float(s) - mu0 - k)
        g[i] = acc
        if cp is None and acc > h:
            cp = i
        if cp2 is None and acc > h2:
            cp2 = i
    return dict(g=g, cp=cp, cp2=cp2)
