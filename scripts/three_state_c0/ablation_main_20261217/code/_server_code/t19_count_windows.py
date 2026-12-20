# -*- coding: utf-8 -*-
import h5py, numpy as np
D = "/root/autodl-tmp/data/AGTF30/AGTF30_HPTLPT.h5"
W = 60; STR = 60
f = h5py.File(D, "r")
A = f["A_dev"][:]
total_hw = 0; per_unit = {}
for u in sorted(np.unique(A[:, 0]).astype(int).tolist()):
    m = A[:, 0] == u; hs = A[m, 3]
    n = len(hs)
    hw = sum(1 for t in range(W - 1, n, STR) if t + 1 < n and hs[t + 1] == 1)
    per_unit[int(u)] = hw; total_hw += hw
print("HPTLPT dev healthy windows total:", total_hw, "n_dev_units:", len(per_unit))
print("per-unit sample:", dict(list(per_unit.items())[:5]))
print("ep300 est steps:", 300 * total_hw // 64)
