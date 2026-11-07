# -*- coding: utf-8 -*-
"""iso_condition_correction.py 的单元测试（无需 h5py / GPU / 真实数据）。

运行：
    cd 参考资料/scripts
    python -m pytest test_iso_condition_correction.py -v
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iso_condition_correction as iso  # noqa: E402


# ---------------------------------------------------------------- 参考工况
def test_isa_sea_level_pressure():
    assert iso.isa_pressure_kpa(0.0) == pytest.approx(101.325, rel=1e-9)


def test_isa_pressure_decreases_with_altitude():
    p = iso.isa_pressure_kpa(np.array([0.0, 3000.0, 10000.0]))
    assert p[0] > p[1] > p[2]
    assert p[2] == pytest.approx(26.4, abs=0.5)   # 10 km 约 26.4 kPa


def test_isa_rejects_out_of_range_altitude():
    with pytest.raises(ValueError):
        iso.isa_pressure_kpa(30000.0)


def test_power_factors_are_unity_at_reference():
    assert iso.k_temperature(iso.ISO_T_REF_C) == pytest.approx(1.0)
    assert iso.k_pressure(iso.ISO_P_REF_KPA) == pytest.approx(1.0)
    assert iso.k_humidity(iso.ISO_RH_REF) == pytest.approx(1.0)
    assert iso.combined_power_factor(iso.ISO_T_REF_C, iso.ISO_P_REF_KPA) == pytest.approx(1.0)


def test_temperature_sensitivity_direction():
    """环温升高 -> 出力修正系数 < 1（工程经验 -0.5%/°C）。"""
    assert iso.k_temperature(25.0) == pytest.approx(0.95)
    assert iso.k_temperature(5.0) == pytest.approx(1.05)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        iso.k_pressure(0.0)
    with pytest.raises(ValueError):
        iso.k_humidity(1.5)
    with pytest.raises(ValueError):
        iso.theta_from_t2(np.array([0.0]))


# ---------------------------------------------------------------- 单位换算
def test_to_kelvin():
    assert iso.to_kelvin(np.array([518.67]), "R")[0] == pytest.approx(288.15, abs=1e-2)
    assert iso.to_kelvin(np.array([288.15]), "K")[0] == pytest.approx(288.15)
    assert iso.to_kelvin(np.array([15.0]), "C")[0] == pytest.approx(288.15)
    with pytest.raises(ValueError):
        iso.to_kelvin(np.array([1.0]), "F")


def test_to_meters():
    assert iso.to_meters(np.array([1000.0]), "ft")[0] == pytest.approx(304.8)
    assert iso.to_meters(np.array([1000.0]), "m")[0] == pytest.approx(1000.0)
    with pytest.raises(ValueError):
        iso.to_meters(np.array([1.0]), "km")


# ---------------------------------------------------------------- 通道分类
@pytest.mark.parametrize("name,kind", [
    ("Nf", "speed"), ("Nc", "speed"), ("NRf", "speed"),
    ("Wf", "flow"),
    ("P2", "pressure"), ("P15", "pressure"), ("Ps30", "pressure"),
    ("T24", "temperature"), ("T48", "temperature"),
    ("T2", "skip"), ("SmHPT", "skip"), ("SmFan", "skip"),
])
def test_classify_channel(name, kind):
    assert iso.classify_channel(name) == kind


# ---------------------------------------------------------------- 相似参数不变性
def test_corrected_speed_invariance():
    """若 N ∝ √θ，修正后应为常数 —— 这正是"抹平工况"的定义。"""
    theta = np.linspace(0.88, 1.15, 60)
    X = np.column_stack([8000.0 * np.sqrt(theta), 12000.0 * np.sqrt(theta)])
    Xc, kinds = iso.correct_channels(X, ["Nf", "Nc"], theta, 1.0)
    assert kinds == {"Nf": "speed", "Nc": "speed"}
    assert np.allclose(Xc[:, 0], 8000.0, rtol=1e-10)
    assert np.allclose(Xc[:, 1], 12000.0, rtol=1e-10)


def test_corrected_flow_invariance():
    theta = np.linspace(0.9, 1.1, 40)
    delta = np.linspace(0.7, 1.0, 40)
    X = (1.2 * delta * np.sqrt(theta))[:, None]
    Xc, _ = iso.correct_channels(X, ["Wf"], theta, delta)
    assert np.allclose(Xc[:, 0], 1.2, rtol=1e-10)


def test_corrected_pressure_invariance():
    delta = np.linspace(0.65, 1.0, 30)
    X = (20.0 * delta)[:, None]
    Xc, _ = iso.correct_channels(X, ["P30"], 1.0, delta)
    assert np.allclose(Xc[:, 0], 20.0, rtol=1e-10)


def test_corrected_temperature_invariance():
    theta = np.linspace(0.9, 1.1, 25)
    X = (600.0 * theta)[:, None]
    Xc, _ = iso.correct_channels(X, ["T48"], theta, 1.0)
    assert np.allclose(Xc[:, 0], 600.0, rtol=1e-10)


def test_skip_channels_untouched():
    theta = np.full(10, 1.2)
    X = np.ones((10, 2)) * 7.0
    Xc, kinds = iso.correct_channels(X, ["T2", "SmHPT"], theta, 1.0)
    assert np.allclose(Xc, X)
    assert set(kinds.values()) == {"skip"}


def test_reference_conditions_are_identity():
    rng = np.random.default_rng(0)
    X = rng.normal(50, 1, size=(20, 4))
    Xc, _ = iso.correct_channels(X, ["Nf", "Wf", "P30", "T48"], 1.0, 1.0)
    assert np.allclose(Xc, X)


def test_shape_and_theta_validation():
    X = np.ones((10, 2))
    with pytest.raises(ValueError):
        iso.correct_channels(X, ["Nf"], 1.0, 1.0)          # names 长度不符
    with pytest.raises(ValueError):
        iso.correct_channels(X, ["Nf", "Nc"], np.zeros(10), 1.0)   # θ<=0
    with pytest.raises(ValueError):
        iso.correct_channels(np.ones(10), ["Nf"], 1.0, 1.0)        # 非二维


# ---------------------------------------------------------------- 可检测性
def test_within_condition_variance_detects_correction():
    """压力通道随工况线性变化：修正后工况内标准差应显著下降。"""
    cond = np.linspace(0.0, 1.0, 400)
    delta = 0.85 + 0.15 * cond
    rng = np.random.default_rng(1)
    X = (20.0 * delta + rng.normal(0, 0.05, cond.size))[:, None]

    Xc, _ = iso.correct_channels(X, ["P30"], 1.0, delta)
    rows = iso.variance_reduction_report(X, Xc, cond, ["P30"], n_bins=8)
    assert rows[0]["sd_after"] < rows[0]["sd_before"]
    assert rows[0]["ratio"] < 0.6


def test_within_condition_variance_requires_spread():
    with pytest.raises(ValueError):
        iso.within_condition_variance(np.ones((50, 1)), np.ones(50), n_bins=8)


# ---------------------------------------------------------------- W 矩阵解析
def test_conditions_from_W_reference_row():
    W = np.array([[0.0, 0.0, 50.0, 518.67],
                  [0.0, 0.2, 80.0, 518.67]])
    theta, delta, meta = iso.conditions_from_W(W, ["alt", "Mach", "TRA", "T2"], "ft", "R")
    assert theta[0] == pytest.approx(1.0, abs=1e-4)
    assert delta[0] == pytest.approx(1.0, abs=1e-6)
    assert meta["alt_unit"] == "ft" and meta["t2_unit"] == "R"


def test_conditions_from_W_autodetect_units():
    W = np.array([[10000.0, 0.5, 70.0, 520.0],
                  [30000.0, 0.8, 90.0, 500.0]])
    _, delta, meta = iso.conditions_from_W(W, ["alt", "Mach", "TRA", "T2"], None, None)
    assert meta["alt_unit"] == "ft"
    assert meta["t2_unit"] == "R"
    assert delta[0] > delta[1]        # 高空压力更低


def test_conditions_from_W_missing_channel():
    with pytest.raises(KeyError):
        iso.conditions_from_W(np.ones((3, 2)), ["Mach", "TRA"], None, None)
