# -*- coding: utf-8 -*-
import h5py
with h5py.File("/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5", "r") as f:
    print("W_var:", [x.decode() for x in f["W_var"][:]])
    print("X_s_var:", [x.decode() for x in f["X_s_var"][:]])
    print("W_dev shape:", f["W_dev"].shape)
    import numpy as np
    W = f["W_dev"][:1000]
    print("W stats: min", W.min(axis=0), "max", W.max(axis=0), "mean", W.mean(axis=0))
