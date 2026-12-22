# -*- coding: utf-8 -*-
"""T34 AG分支float32修复预验：5变体dev float32→窗口均值→float64 strict统计哈希,对比T19 full42（HPTLPT应ecc3146696）。"""
import os, sys, json, hashlib
sys.path.insert(0, "/root/autodl-tmp/code/src")
import numpy as np, h5py
T19 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout"
W = 60; STR = 60
def nc_ok(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
allok = True
for V in ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]:
    pk = np.load(f"{T19}/checkpoints/t19_{V}_full_s42_partition_keys.npz", allow_pickle=True)
    f = h5py.File(f"/root/autodl-tmp/data/AGTF30/AGTF30_{V}.h5", "r")
    Adev = f["A_dev"][:]; Xdev = f["X_s_dev"][:]; Wdev = f["W_dev"][:]; f.close()
    dev_g = {}
    for u in np.unique(Adev[:, 0]):
        m = Adev[:, 0] == u
        dev_g[int(u)] = {"X": Xdev[m].astype(np.float32), "W": Wdev[m, :4].astype(np.float32), "cyc": Adev[m, 1].astype(int)}
    tw = []
    for (u, t) in pk["train_keys"]:
        u, t = int(u), int(t); g = dev_g[u]
        if nc_ok(g["cyc"], t): tw.append((g["X"][t - W + 1:t + 1], g["W"][t - W + 1:t + 1].mean(0)))
    _tr = np.stack([xw for xw, _ in tw]).astype(np.float64)
    _tc = np.stack([ww for _, ww in tw]).astype(np.float64)
    mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
    mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
    sha = hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest()
    fcfg = json.load(open(f"{T19}/configs/t19_{V}_full_s42.json"))
    full_sha = (fcfg.get("strict_stats") or {}).get("stats_sha256", "")
    match = sha == full_sha
    allok = allok and match
    print(f"{V}: train={len(tw)} sha={sha[:16]} full42={full_sha[:16]} match={match}")
print("AG_HASH_PREVERIFY", "ALL_MATCH" if allok else "MISMATCH")
sys.exit(0 if allok else 1)
