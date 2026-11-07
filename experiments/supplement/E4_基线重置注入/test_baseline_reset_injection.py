# -*- coding: utf-8 -*-
"""baseline_reset_injection.py 的单元测试（无需真实数据）。

运行：
    cd 参考资料/scripts
    python -m pytest test_baseline_reset_injection.py -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_reset_injection as bri  # noqa: E402


def _clean_series(n=400, d=1, seed=2, noise=0.0):
    """精确线性退化序列：level(t) = 3 * t，方向固定。"""
    t = np.linspace(0.0, 1.0, n)
    vec = np.ones(d) / np.sqrt(d)
    base = np.full(d, 10.0)
    x = base + np.outer(3.0 * t, vec)
    if noise:
        x = x + np.random.default_rng(seed).normal(0, noise, size=(n, d))
    return x, base, vec


# ---------------------------------------------------------------- 方向估计
def test_estimate_direction_recovers_true_direction():
    x, _, vec = _clean_series(d=1)
    _, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    assert np.allclose(np.abs(v), np.abs(vec), atol=1e-8)


def test_estimate_direction_multichannel():
    x, base, vec = _clean_series(d=3)
    b, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    # 估计基线 = 早期健康段均值（含线性退化带来的轻微偏移，属预期行为）
    assert np.allclose(b, x[:50].mean(axis=0), atol=1e-9)
    assert np.allclose(b - base, (b - base)[0], atol=1e-9)   # 三通道同偏移
    assert float(np.dot(v, vec)) > 0.99                       # 方向与真实同向


def test_estimate_direction_rejects_bad_healthy_rows():
    x, _, _ = _clean_series(n=100)
    with pytest.raises(ValueError):
        bri.estimate_baseline_and_direction(x, healthy_rows=100)
    with pytest.raises(ValueError):
        bri.estimate_baseline_and_direction(x, healthy_rows=2)


# ---------------------------------------------------------------- 注入语义
def test_inject_removes_exact_fraction():
    x, _, _ = _clean_series()
    base, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    lv = bri.degradation_level(x, base, v)
    xw, info = bri.inject_water_wash(x, [200], recovery=0.5, healthy_rows=50)

    ev = info["events"][0]
    assert ev["row"] == 200
    assert ev["level_before"] == pytest.approx(float(lv[199]), abs=1e-9)
    assert ev["applied"] == pytest.approx(0.5 * float(lv[199]), abs=1e-9)

    lv_w = bri.degradation_level(xw, base, v)
    assert lv_w[200] == pytest.approx(float(lv[200]) - ev["applied"], abs=1e-9)
    # 事件前不受影响
    assert np.allclose(lv_w[:200], lv[:200])


def test_inject_full_recovery_resets_to_zero():
    x, _, _ = _clean_series()
    base, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    xw, _ = bri.inject_water_wash(x, [200], recovery=1.0, healthy_rows=50)
    lv_w = bri.degradation_level(xw, base, v)
    # 全清除后仅剩"事件前后一个步长"的增量（斜率 ~3/399）
    assert abs(float(lv_w[200])) < 0.05


def test_inject_multiple_events_are_cumulative():
    x, _, _ = _clean_series()
    base, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    lv = bri.degradation_level(x, base, v)
    xw, info = bri.inject_water_wash(x, [100, 200, 300], recovery=0.5, healthy_rows=50)
    assert len(info["events"]) == 3
    removed = [e["removed"] for e in info["events"]]
    assert all(r > 0 for r in removed)
    # 自洽：施加的清除量 = recovery × 该时刻事件前退化量
    for e in info["events"]:
        assert e["applied"] == pytest.approx(0.5 * e["level_before"], abs=1e-9)
    # 末点退化量应显著低于未注入
    lv_w = bri.degradation_level(xw, base, v)
    assert float(lv_w[-1]) < float(lv[-1])


def test_inject_preserves_shape_and_dtype_kind():
    x, _, _ = _clean_series(d=2)
    xw, _ = bri.inject_water_wash(x, [150], recovery=0.3, healthy_rows=50)
    assert xw.shape == x.shape
    assert np.issubdtype(xw.dtype, np.floating)


def test_inject_rejects_bad_args():
    x, _, _ = _clean_series()
    with pytest.raises(ValueError):
        bri.inject_water_wash(x, [100], recovery=0.0)
    with pytest.raises(ValueError):
        bri.inject_water_wash(x, [100], recovery=1.5)
    with pytest.raises(ValueError):
        bri.inject_water_wash(x, [], recovery=0.5)
    with pytest.raises(ValueError):
        bri.inject_water_wash(x, [0, 400], recovery=0.5)   # 越界事件被过滤后为空


# ---------------------------------------------------------------- 评估指标
def test_alarm_series_flags_drift():
    x, base, v = _clean_series(noise=0.01)
    lv = bri.degradation_level(x, base, v)
    alarms = bri.alarm_series(lv, k=3.0, healthy_rows=50)
    assert alarms[:50].sum() == 0          # 健康段无告警
    assert alarms[300:].mean() > 0.9       # 漂移末期几乎持续告警


def test_reset_impact_reports_step_shock():
    x, _, _ = _clean_series(noise=0.01)
    base, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    xw, _ = bri.inject_water_wash(x, [200], recovery=0.5, healthy_rows=50)
    lv_w = bri.degradation_level(xw, base, v)
    imp = bri.reset_impact(lv_w, [200], halfwin=20, k=3.0, healthy_rows=50)
    assert imp["max_step_z"] > 5.0          # 重置点突变远大于健康段噪声
    assert imp["drift_period_alarm_rate"] >= 0.0


def test_reset_impact_alarm_rate_drops_after_wash():
    x, _, _ = _clean_series(noise=0.01)
    base, v = bri.estimate_baseline_and_direction(x, healthy_rows=50)
    xw, _ = bri.inject_water_wash(x, [200], recovery=1.0, healthy_rows=50)
    lv_w = bri.degradation_level(xw, base, v)
    imp = bri.reset_impact(lv_w, [200], halfwin=20, k=3.0, healthy_rows=50)
    ev = imp["events"][0]
    assert ev["alarm_rate_pre"] > ev["alarm_rate_post"]


def test_reset_impact_rejects_out_of_range_events():
    lv = np.linspace(0, 1, 100)
    with pytest.raises(ValueError):
        bri.reset_impact(lv, [500], healthy_rows=20)


def test_alarm_series_rejects_short_series():
    with pytest.raises(ValueError):
        bri.alarm_series(np.zeros(10), healthy_rows=20)


# ---------------------------------------------------------------- 端到端
def test_demo_runs():
    assert bri._demo() == 0


def test_demo_series_shape():
    x = bri.make_demo_series(n=200, d=3)
    assert x.shape == (200, 3)
