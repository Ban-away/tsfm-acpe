# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/root/autodl-tmp/code/src")
import numpy as np
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
W = 60; STR = 60
ad = get_adapter(load_config(None, {"data.kind": "ncmapss", "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "data.dataset": "DS02"}))
EXPECT = {2: 14144, 5: 17134, 10: 15796, 16: 12691, 18: 14774}
def nc(cyc, t): return cyc[t - W + 1] == cyc[t] and t + 1 < len(cyc) and cyc[t + 1] == cyc[t]
allok = True
for u in [2, 5, 10, 16, 18]:
    ud = ad.load_unit(u); X, cyc = ud["X"], ud["cyc"]
    we = list(window_ends(X.shape[0], W, 1, STR))
    wt_nc = [t for t in we if nc(cyc, t) and t >= W]
    rng = [t for t in range(W - 1, len(X) - 1, STR) if nc(cyc, t) and t >= W]
    m = len(wt_nc) == EXPECT[u]
    allok = allok and m
    print(f"leave{u}: window_ends_nc={len(wt_nc)} range_nc={len(rng)} 期望{EXPECT[u]} window_ends_match={m}")
print("GRID_CHECK", "ALL_MATCH" if allok else "MISMATCH")
