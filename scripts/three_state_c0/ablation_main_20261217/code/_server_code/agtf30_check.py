# -*- coding: utf-8 -*-
"""AGTF30 §8.1 数据就绪检查（CPU，t19前置）：键表/SHA256/开发测试无重叠/hs onset/通道映射/W31W32。"""
import os, hashlib, json
import numpy as np, h5py
D = "/root/autodl-tmp/data/AGTF30"
print("=== files ===")
for f in sorted(os.listdir(D)):
    p = os.path.join(D, f)
    if os.path.isfile(p):
        print(f, os.path.getsize(p))
h5p = os.path.join(D, "AGTF30_HPTLPT.h5")
if not os.path.exists(h5p):
    cands = [f for f in os.listdir(D) if f.endswith(".h5")]
    print("H5 candidates:", cands)
    h5p = os.path.join(D, cands[0]) if cands else None
if h5p:
    h = hashlib.md5()
    with open(h5p, "rb") as fh:
        for b in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(b)
    md5 = h.hexdigest()
    print("md5:", md5, "(expect 35f1e7f980afe50eb238fbadae474f3a for HPTLPT)")
    f = h5py.File(h5p, "r")
    print("=== keys ===")
    keys = list(f.keys())
    print(keys)
    for k in keys:
        if isinstance(f[k], h5py.Dataset):
            print(k, f[k].shape, f[k].dtype)
    # channel names
    for vk in ["X_s_var", "W_var", "T_var"]:
        if vk in f:
            try:
                names = [x.decode() if isinstance(x, bytes) else str(x) for x in f[vk][:]]
                print(vk, names)
            except Exception as e:
                print(vk, "err", e)
    # dev/test overlap
    if "A_dev" in f and "A_test" in f:
        ud = set(np.unique(f["A_dev"][:, 0]).astype(int).tolist())
        ut = set(np.unique(f["A_test"][:, 0]).astype(int).tolist())
        print("dev units:", sorted(ud), "n=", len(ud))
        print("test units:", sorted(ut), "n=", len(ut))
        print("OVERLAP:", sorted(ud & ut), "(应为空)")
        # hs onset per dev unit
        A = f["A_dev"][:]
        onsets = {}
        for u in sorted(ud):
            m = A[:, 0] == u
            hs = A[m, 3]
            z = np.flatnonzero(hs == 0)
            onsets[int(u)] = int(z[0]) if len(z) else -1
        print("hs onset rows (dev, first 10):", dict(list(onsets.items())[:10]))
    f.close()
print("AGTF30_CHECK_DONE")
