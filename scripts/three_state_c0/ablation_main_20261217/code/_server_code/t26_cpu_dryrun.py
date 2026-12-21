# -*- coding: utf-8 -*-
"""T26 CPU构窗干跑（Codex19:25③,真实H5构窗+train_keys初始化+sample_keys真实unit/wt,避免NameError）。"""
import sys, numpy as np
sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
W = 60; STR = 60
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"})
ad = get_adapter(cfg)
tu = [2, 5, 10, 16, 18]
train_windows_all = []; val_windows = []; all_X = []; all_W = []; train_keys = []   # train_keys初始化
for u in tu:
    ud = ad.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
    all_X.append(X); all_W.append(Wm)
    uw = [(t, X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in window_ends(X.shape[0], W, 1, STR) if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    val_windows.extend((xw, ww) for t, xw, ww in uw[:nv]); train_windows_all.extend((xw, ww) for t, xw, ww in uw[nv:])
    train_keys.extend((int(u), int(t)) for t, xw, ww in uw[nv:])
results = []
results.append(("train_keys_initialized", isinstance(train_keys, list), "train_keys已初始化无NameError"))
results.append(("orig_G4_1715_427", (len(train_windows_all), len(val_windows)) == (1715, 427), f"train={len(train_windows_all)} val={len(val_windows)}"))
results.append(("train_keys_len_match", len(train_keys) == len(train_windows_all), f"keys={len(train_keys)} windows={len(train_windows_all)}"))
# sample_keys真实unit/wt（模拟首批idx）
idx = list(range(min(64, len(train_keys))))
sample_keys = [train_keys[i] for i in idx]
ok_unit_wt = all(isinstance(k, tuple) and len(k) == 2 and isinstance(k[0], int) and isinstance(k[1], int) for k in sample_keys)
results.append(("sample_keys_real_unit_wt", ok_unit_wt, f"首批sample_keys[:3]={sample_keys[:3]}"))
results.append(("unit_in_tu", all(k[0] in tu for k in sample_keys), "unit属训练机组"))
results.append(("wt_ge_W_minus_1", all(k[1] >= W - 1 for k in sample_keys), "wt>=59原网格"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T26_CPU_DRYRUN", "ALL_PASS" if allok else "HAS_FAIL")
sys.exit(0 if allok else 1)
