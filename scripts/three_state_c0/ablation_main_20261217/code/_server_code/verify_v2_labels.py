# -*- coding: utf-8 -*-
"""P1-A前置验证：v2标签DS02官方表9/9 + 测试y/yl与复核一致 + 训练/验证窗1715/427。"""
import sys
sys.path.insert(0, "/root/autodl-tmp/code/src")
import numpy as np
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

cfg = load_config(None, {"data.kind": "ncmapss",
                         "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5",
                         "data.dataset": "DS02"})
ad = get_adapter(cfg)
df, chk = build_or_load(ad, "/root/autodl-tmp/code/runs/cache_v2_p0a", dataset="DS02", window_len=60, stride=60)
print("official_check:", chk)
assert chk.get("all_match"), chk
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
W = 60; STR = 60
n_train = n_val = 0
for u in tu:
    ud = ad.load_unit(u); cyc = ud["cyc"]
    wt = window_ends(ud["X"].shape[0], W, 1, STR)
    hw = [t for t in wt if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(hw) * 0.2))
    n_val += nv; n_train += len(hw) - nv
print("train/val:", n_train, n_val)
assert (n_train, n_val) == (1715, 427)
ys = yls = n_test = 0
for u in TEST:
    ud = ad.load_unit(u); X = ud["X"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    lab = label_row(df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    yl = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    ys += int(y.sum()); yls += int(yl.sum()); n_test += len(wt)
print("test windows:", n_test, "y_sum:", ys, "yl_sum:", yls)
assert n_test == 33692 and ys == 23257 and yls == 11629, (n_test, ys, yls)
print("V2_VERIFY_PASS")
