# -*- coding: utf-8 -*-
"""决策层测试：CUSUM（k 正分位/h/h₂）、M窗N次确认、episode 分类、四级状态机。"""
import numpy as np

from tsfm_acpe.decision.cusum import fit_params, run_cusum
from tsfm_acpe.decision.fusion import persist_confirm, fuse_anomaly, episodes_from, classify_episodes
from tsfm_acpe.decision.states import four_levels, attribute_channels


def _cfg(k_pct=90.0, h=5.0, h2=8.0, k_mode="percentile"):
    return {"cusum": {"k_mode": k_mode, "k_percentile": k_pct, "k_sigma": 0.5,
                      "h_sigma": h, "h2_sigma": h2}}


def test_cusum_ramp_detection():
    rng = np.random.default_rng(0)
    early = rng.normal(0, 0.01, 500)               # 早期噪声
    ramp = np.arange(300) / 300 * 0.5              # 每窗 +δ 斜坡（总升 0.5）
    s = np.concatenate([early, early[:300] + ramp])
    p = fit_params(s[:500], _cfg())
    assert p["k"] > 0 and not p["k_nonpositive"]   # ADR-0002：正分位死区
    out = run_cusum(s, p)
    assert out["cp"] is not None and 500 <= out["cp"] < 1300
    assert out["cp2"] is None or out["cp2"] >= out["cp"]


def test_cusum_negative_k_flag():
    """pilot v4c 教训：detrend 后低分位可能为负 → 必须显式置标志（不静默修正）。"""
    s = np.concatenate([np.linspace(-0.05, 0.0, 400), np.zeros(100)])
    p = fit_params(s[:400], _cfg(k_pct=75.0))
    assert p["k_nonpositive"] is True


def test_persist_confirm():
    al = np.array([0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0], bool)
    out = persist_confirm(al, M=3, N=2)
    assert not out[1]           # 只有 1 次
    assert out[4]               # [1,0,1,1] 窗内 ≥2
    assert out[9] and out[10]


def test_episodes_and_classify():
    al = np.zeros(20, bool)
    al[2:4] = True              # episode 长度 2 ✓
    al[7:8] = True              # 长度 1 < min_episode，丢弃
    eps = episodes_from(al, min_episode=2)
    assert eps == [(2, 4)]
    rows = np.arange(20) * 10
    res = classify_episodes(eps, rows, first_row=0, t_s_row=25, eol_row=200)
    assert res["detected"] and res["delay_rows"] == rows[2] - 25
    res2 = classify_episodes(eps, rows, first_row=0, t_s_row=100, eol_row=200)
    assert not res2["detected"] and res2["n_false_early"] == 1


def test_fuse_anomaly():
    persist = np.array([0, 0, 1, 1, 1, 0, 1], bool)
    assert fuse_anomaly(None, persist).sum() == 0            # 无变点 → 无异常级
    out = fuse_anomaly(2, persist)
    assert out.tolist() == [False, False, True, True, True, False, True]


def test_four_levels():
    n = 10
    cross = np.array([0, 0, 1, 0, 1, 1, 1, 0, 1, 1], bool)
    g = np.array([0, 0, .1, .2, .3, .4, 9, 9, 9, 9], float)   # idx6 越 h=5, idx8 越 h₂=8
    persist = persist_confirm(cross, M=3, N=2)
    lvl = four_levels(cross, g, cp_idx=6, cp2_idx=8, persist_conf=persist)
    assert lvl[0] == 0                          # 健康
    assert lvl[2] == 1                          # g>0 → 亚健康
    assert (lvl[6:8] == 2).all()                # 变点后持续踩线 → 异常
    assert (lvl[8:] == 3).all()                 # 越过 h₂ → 故障


def test_attribution():
    per_ch = np.zeros((10, 4))
    per_ch[:, 2] = 0.9
    per_ch[:, 0] = 0.1
    al = np.zeros(10, bool)
    al[5:] = True
    top = attribute_channels(per_ch, al, ["c0", "c1", "c2", "c3"], topk=2)
    assert top[0][0] == "c2" and len(top) == 2
