# -*- coding: utf-8 -*-
import numpy as np, json
D = "/root/autodl-tmp/logs_results/g6_condition_audit"
for fn in ["windows_cond.npz", "g6_split_masks.npz"]:
    z = np.load(f"{D}/{fn}")
    print(fn, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
    for k in z.files[:6]:
        print("  ", k, z[k][:3])
s = json.load(open(f"{D}/g6_splits.json"))
print("sha256", s["sha256"][:16])
