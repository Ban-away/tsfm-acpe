# -*- coding: utf-8 -*-
"""最小实验验证器单测：DP1 回归门 + DP2 信号门判定逻辑（mock metrics）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))


def _mock_metrics(auc_late_per_unit, auc_late_mean=None):
    pu = {str(k): {"auc_roll_late": v} for k, v in auc_late_per_unit.items()}
    summary = {"auc_roll_late_mean": auc_late_mean if auc_late_mean is not None
               else sum(auc_late_per_unit.values()) / len(auc_late_per_unit)}
    return {"per_unit": pu, "summary": summary}


def test_dp1_pass():
    from minimal_verify import check_dp1, PILOT_REF
    # ν 数字与 pilot 差 ≤0.03
    mock = _mock_metrics({11: 0.715, 14: 0.750, 15: 0.610})
    r = check_dp1(mock)
    assert r["pass"] is True
    for u in [11, 14, 15]:
        assert r["per_unit"][u]["pass"] is True


def test_dp1_fail():
    from minimal_verify import check_dp1
    mock = _mock_metrics({11: 0.60, 14: 0.756, 15: 0.602})  # u11 差 0.12 > 0.03
    r = check_dp1(mock)
    assert r["pass"] is False
    assert r["per_unit"][11]["pass"] is False
    assert r["per_unit"][14]["pass"] is True


def test_dp1_missing_unit():
    from minimal_verify import check_dp1
    mock = _mock_metrics({11: 0.720, 14: 0.756})  # 缺 u15
    r = check_dp1(mock)
    assert r["pass"] is False
    assert r["per_unit"][15]["status"] == "MISSING"


def test_dp2_signal_pass():
    from minimal_verify import check_dp2_signal
    m0 = _mock_metrics({}, auc_late_mean=0.49)
    m1a = _mock_metrics({}, auc_late_mean=0.52)
    r = check_dp2_signal(m0, m1a)
    assert r["signal"] is True
    assert r["delta"] == 0.03


def test_dp2_no_signal():
    from minimal_verify import check_dp2_signal
    m0 = _mock_metrics({}, auc_late_mean=0.49)
    m1a = _mock_metrics({}, auc_late_mean=0.495)
    r = check_dp2_signal(m0, m1a)
    assert r["signal"] is False
    assert r["delta"] == 0.005


def test_dp2_missing_metrics():
    from minimal_verify import check_dp2_signal
    r = check_dp2_signal(None, None)
    assert r["signal"] is False
    assert r["delta"] is None
