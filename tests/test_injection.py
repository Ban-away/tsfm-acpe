# -*- coding: utf-8 -*-
"""注入轴测试（E08 单元级）：四类故障注入的位置/幅度正确性 + Q 支路对注入的响应方向。"""
import numpy as np

from tsfm_acpe.injection.faults import inject_fault, FAULT_TYPES


def _X(n=1000, c=6, seed=1):
    return np.random.default_rng(seed).normal(50, 2, (n, c)).astype(np.float32)


def test_spike():
    X = _X()
    Xm, gt = inject_fault(X, "spike", channel=2, start=400, intensity=5.0)
    assert gt["row_end"] - gt["row_start"] == 1
    assert abs(Xm[400, 2] - X[400, 2]) > 5 * 1.5      # ≈5σ 偏移
    assert np.allclose(np.delete(Xm[:, 2], 400), np.delete(X[:, 2], 400))


def test_stuck():
    X = _X()
    Xm, gt = inject_fault(X, "stuck", channel=1, start=200, intensity=0, duration=50)
    assert np.all(Xm[200:250, 1] == Xm[200, 1])       # 冻结=常数
    assert gt["row_end"] == 250


def test_drift():
    X = _X()
    Xm, gt = inject_fault(X, "drift", channel=3, start=300, intensity=3.0, duration=100)
    d = (Xm[300:400, 3] - X[300:400, 3]).astype(float)
    assert d[-1] > d[0] and d[-1] > 0                 # 单调上升斜坡
    assert abs(d[-1] - gt["amp"]) < 1e-3


def test_gain():
    X = _X()
    Xm, gt = inject_fault(X, "gain", channel=0, start=100, intensity=2.0, duration=40)
    ratio = Xm[100:140, 0] / X[100:140, 0]
    assert np.allclose(ratio, 1.2, atol=1e-5)         # 1 + 0.1×intensity


def test_q_responds_to_injection():
    """注入漂移后 Q_det 后期均值应上升（注入轴可被 Q 支路感知的方向性检查）。

    参考段（early_w=80 窗 ≈ 行 0–320）必须完全早于注入起点（行 400），否则漂移被吸收进包络。
    """
    from tsfm_acpe.branches.q_baseline import QBaseline
    X = _X(n=1200, c=6, seed=5)
    W = np.zeros((1200, 0), np.float32)
    qb = QBaseline(early_w=80, k_bins=1, min_per_bin=5, detrend="bin_mean")
    step = 4
    base = qb.fit_score(X[::step], W[::step])["scores_det"]
    Xi, gt = inject_fault(X, "drift", channel=2, start=400, intensity=8.0, duration=800)
    inj = qb.fit_score(Xi[::step], W[::step])["scores_det"]
    assert gt["row_start"] // step > 80              # 注入起点在参考段之后
    assert inj[-40:].mean() > base[-40:].mean() + 0.1


def test_all_types_registered():
    assert set(FAULT_TYPES) == {"spike", "stuck", "drift", "gain"}
