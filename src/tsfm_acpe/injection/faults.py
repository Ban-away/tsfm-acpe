# -*- coding: utf-8 -*-
"""四类注入故障（手册 §7.4）：spike 尖峰 / stuck 卡滞 / drift 漂移 / gain 增益偏置。

注入在准健康段（holdout unit 20 或 Petrobras normal 段）；强度以通道早期 σ 为单位（intensity×σ）；
返回修改后 X 与真值 dict（channel, row_start, row_end, type, intensity）——供检出率与定位命中率评测。
每类 3 强度 × 10 位置 × 3 种子（E08 设计）。
"""
import numpy as np

FAULT_TYPES = ("spike", "stuck", "drift", "gain")


def inject_fault(X, fault_type, channel, start, intensity, sigma_ref=None, duration=30, seed=0):
    """X (T, C) 就地拷贝修改。start: 行号；duration: 行（spike 用前 1 行，可传 duration=1）。

    sigma_ref: 各通道参考尺度（默认用 X 前 1/3 段 std）。返回 (X_mod, gt)。
    """
    rng = np.random.default_rng(seed)
    if fault_type not in FAULT_TYPES:
        raise ValueError(f"未知故障类型 {fault_type}，可选 {FAULT_TYPES}")
    X = X.copy()
    C = X.shape[1]
    if sigma_ref is None:
        sigma_ref = X[:max(len(X) // 3, 2)].std(axis=0) + 1e-8
    amp = intensity * float(sigma_ref[channel])
    end = min(start + duration, len(X))
    if fault_type == "spike":
        end = min(start + 1, len(X))
        X[start:end, channel] += amp * rng.choice([-1.0, 1.0])
    elif fault_type == "stuck":
        X[start:end, channel] = X[start, channel]  # 冻结在卡滞起始值（噪声消失=卡滞特征）
    elif fault_type == "drift":
        ramp = np.linspace(0.0, amp, end - start)
        X[start:end, channel] += ramp
    elif fault_type == "gain":
        X[start:end, channel] *= (1.0 + intensity * 0.1)  # 增益偏置按 10%×intensity 比例
    gt = dict(type=fault_type, channel=int(channel), row_start=int(start), row_end=int(end),
              intensity=float(intensity), amp=float(amp))
    return X, gt
