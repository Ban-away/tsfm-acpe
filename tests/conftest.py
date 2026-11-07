# -*- coding: utf-8 -*-
"""共享 fixtures：合成 N-CMAPSS 风格 h5（结构逐键对齐官方文件），供全链路测试离线跑通。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

N_CH = 14
CYC_LEN = 500
N_CYC = 6


def _make_unit(rng, unit_id, drift, t_s_cyc=4):
    n = N_CYC * CYC_LEN
    cyc = np.repeat(np.arange(N_CYC), CYC_LEN)
    regime = np.repeat(np.array([0, 1, 2, 0, 1, 2])[:N_CYC], CYC_LEN)
    W = np.zeros((n, 3), np.float32)
    for r, base in enumerate([(0.0, 0.2, 20.0), (2000.0, 0.4, 40.0), (5000.0, 0.7, 60.0)]):
        m = regime == r
        W[m] = np.array(base) + rng.normal(0, [10.0, 0.01, 0.5], (int(m.sum()), 3))
    X = rng.normal(0, 1, (n, N_CH)).astype(np.float32)
    X[:, :3] += (regime[:, None] * 0.8).astype(np.float32)  # 工况偏移只放前 3 通道
    T = np.zeros((n, 2), np.float32)
    if drift:
        ramp = (cyc / float(N_CYC) * 5.0).astype(np.float32)  # 退化斜坡至 5σ（通道 3、7）
        X[:, 3] += ramp
        X[:, 7] += 0.7 * ramp
        T[:, 0] = -(cyc / float(N_CYC) * 0.02).astype(np.float32)
    hs = np.where(cyc < t_s_cyc, 1.0, 0.0)
    A = np.column_stack([np.full(n, unit_id), cyc, np.tile(np.arange(CYC_LEN), N_CYC), hs]).astype(np.float64)
    return A, X, W, T


@pytest.fixture(scope="session")
def syn_h5(tmp_path_factory):
    import h5py
    path = tmp_path_factory.mktemp("data") / "SYN.h5"
    rng = np.random.default_rng(7)
    dev = [_make_unit(rng, 101, drift=True), _make_unit(rng, 102, drift=False)]
    test = [_make_unit(rng, 111, drift=True)]
    with h5py.File(path, "w") as f:
        for tag, group in (("dev", dev), ("test", test)):
            f[f"A_{tag}"] = np.concatenate([g[0] for g in group], axis=0)
            f[f"X_s_{tag}"] = np.concatenate([g[1] for g in group], axis=0)
            f[f"W_{tag}"] = np.concatenate([g[2] for g in group], axis=0)
            f[f"T_{tag}"] = np.concatenate([g[3] for g in group], axis=0)
        f["X_s_var"] = np.array([f"ch{i}".encode() for i in range(N_CH)])
        f["W_var"] = np.array([b"alt", b"mach", b"tra"])
    return str(path)


@pytest.fixture()
def syn_cfg(syn_h5, tmp_path):
    from tsfm_acpe.config import load_config
    return load_config(None, {
        "data.kind": "ncmapss", "data.path": syn_h5, "data.dataset": "SYN",
        "data.splits": {"train": [], "calib": [102], "hold": [], "test": [111]},
        "window.stride": 30,
        "q.early_w": 60, "q.k_bins": 3, "q.min_per_bin": 5,
        "l.enabled": False,
        "calib.s_segment": "early_w", "calib.source": "self",
        "fusion.M": 5, "fusion.N": 2,
        "run.out_root": str(tmp_path / "runs"), "run.ledger": str(tmp_path / "EXP.md"),
        "run.exp": "TEST", "gates.onset_min_detected": 1,
    })
