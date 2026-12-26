#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在服务器运行（需 numpy）：残差 .npy 形状/有限性抽查核验（只读）。
用法：python remote_residual_check.py --dirs runs reused --root /root/autodl-tmp/a4_verify_1226 --out residual_check.json
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", default=["runs", "reused"])
    ap.add_argument("--out", default="residual_check.json")
    a = ap.parse_args()
    files = []
    for d in a.dirs:
        files += sorted(glob.glob(os.path.join(a.root, d, "*.res.npy")))
    results, n_bad = [], 0
    for p in files:
        rec = {"path": os.path.relpath(p, a.root).replace(os.sep, "/")}
        try:
            arr = np.load(p, allow_pickle=False)
            rec["shape"] = list(arr.shape)
            rec["dtype"] = str(arr.dtype)
            rec["finite_ok"] = bool(np.isfinite(arr).all())
            rec["load_ok"] = True
            if not rec["finite_ok"]:
                n_bad += 1
        except Exception as e:  # noqa: BLE001
            rec["load_ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
            n_bad += 1
        results.append(rec)
    summary = {"num_files": len(files), "num_bad": n_bad,
               "all_ok": n_bad == 0, "numpy_version": np.__version__}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "files": results}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
