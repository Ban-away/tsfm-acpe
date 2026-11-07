# -*- coding: utf-8 -*-
"""Q 支路测试：pilot v4c score_q 逐行等价性锁定 + 信号方向 + detrend 模式行为。"""
import numpy as np
import pytest

from tsfm_acpe.branches.q_baseline import QBaseline


def _pilot_replica(X, W, early_w, K_BINS=3, MIN_PER_BIN=5, topk=3):
    """legacy/pilot/pilot_v3.py score_q + 按箱 detrend 的原样复刻（回归基准）。"""
    from sklearn.cluster import KMeans
    n = len(X)
    early_idx = np.arange(min(early_w, n))
    w_early = W[early_idx]
    km = KMeans(n_clusters=min(K_BINS, len(early_idx)), n_init=3, random_state=0).fit(w_early)
    bins_early = km.labels_
    ql, qh = {}, {}
    for b in range(km.n_clusters):
        m = bins_early == b
        if m.sum() < MIN_PER_BIN:
            continue
        Xb = X[early_idx[m]]
        ql[b] = np.percentile(Xb, 5, axis=0)
        qh[b] = np.percentile(Xb, 95, axis=0)
    scores = np.zeros(n)
    all_bins = km.predict(W)
    for i in range(n):
        b = all_bins[i]
        if b not in ql:
            scores[i] = 0.0
            continue
        x = X[i]
        lo, hi = ql[b], qh[b]
        s = np.maximum(np.maximum(lo - x, 0.0), x - hi) / (hi - lo + 1e-8)
        scores[i] = np.sort(s)[-topk:].mean()
    zq_det = scores.copy()
    for b in np.unique(all_bins[early_idx]):
        mask_e = all_bins[early_idx] == b
        if mask_e.sum() >= MIN_PER_BIN:
            zq_det[all_bins == b] -= scores[early_idx][mask_e].mean()
    return scores, zq_det, all_bins


def _synth(n=600, c=14, seed=3):
    rng = np.random.default_rng(seed)
    reg = np.repeat(np.arange(3), n // 3 + 1)[:n]
    W = np.zeros((n, 3))
    for r, base in enumerate([(0, 0.2, 20), (2000, 0.4, 40), (5000, 0.7, 60)]):
        m = reg == r
        W[m] = np.array(base, float) + rng.normal(0, [5, 0.005, 0.2], (int(m.sum()), 3))
    X = rng.normal(0, 1, (n, c))
    return X.astype(np.float64), W.astype(np.float64)


def test_pilot_equivalence():
    X, W = _synth()
    qb = QBaseline(early_w=150, k_bins=3, min_per_bin=5, detrend="bin_mean", seed=0)
    out = qb.fit_score(X, W)
    s_ref, det_ref, bins_ref = _pilot_replica(X, W, early_w=150)
    assert np.allclose(out["bins"], bins_ref)
    assert np.allclose(out["scores"], s_ref, atol=1e-12)
    assert np.allclose(out["scores_det"], det_ref, atol=1e-12)


def test_drift_signal_direction():
    X, W = _synth(n=900)
    ramp = np.clip(np.arange(900) - 300, 0, None) / 600 * 4.0
    X[:, 3] += ramp
    qb = QBaseline(early_w=150, k_bins=3, min_per_bin=5, detrend="bin_mean")
    out = qb.fit_score(X, W)
    assert out["scores_det"][-100:].mean() > out["scores_det"][:150].mean() + 0.05


def test_detrend_modes():
    X, W = _synth(n=600)
    s_none = QBaseline(early_w=150, k_bins=3, min_per_bin=5, detrend="none").fit_score(X, W)
    s_bin = QBaseline(early_w=150, k_bins=3, min_per_bin=5, detrend="bin_mean").fit_score(X, W)
    s_lin = QBaseline(early_w=150, k_bins=3, min_per_bin=5, detrend="linear").fit_score(X, W)
    assert np.allclose(s_none["scores"], s_none["scores_det"])
    assert abs(s_bin["scores_det"][:150].mean()) < abs(s_none["scores"][:150].mean()) + 1e-9
    assert abs(s_lin["scores_det"][:150].mean()) < 1e-6  # 线性 detrend 后早期均值≈0
    with pytest.raises(ValueError):
        QBaseline(detrend="bogus").fit_score(X, W)


def test_early_too_small_returns_zeros():
    X, W = _synth(n=40)
    out = QBaseline(early_w=30, k_bins=3).fit_score(X, W)  # early_idx<50 → 全零保护（pilot 行为）
    assert np.all(out["scores"] == 0)
