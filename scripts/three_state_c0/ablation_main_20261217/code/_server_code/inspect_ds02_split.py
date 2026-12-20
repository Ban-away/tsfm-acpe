# -*- coding: utf-8 -*-
import h5py, numpy as np, sys
sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.data.windowing import window_ends
D = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
with h5py.File(D, "r") as f:
    for sp in ["dev", "test"]:
        A = f[f"A_{sp}"][:]
        us = sorted(np.unique(A[:, 0]).astype(int).tolist())
        print(sp, "units:", us)
        for u in us:
            n = int((A[:, 0] == u).sum())
            nw = len([t for t in window_ends(n, 60, 1, 60) if t >= 60])
            print(f"  u{u}: rows={n} windows={nw}")
