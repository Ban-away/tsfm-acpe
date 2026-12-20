# -*- coding: utf-8 -*-
import json, os, glob
S = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_smoke"
print("per_seed:", os.listdir(f"{S}/per_seed") if os.path.isdir(f"{S}/per_seed") else [])
cfgp = f"{S}/configs/t19_HPTLPT_full_s42.json"
if os.path.exists(cfgp):
    c = json.load(open(cfgp))
    print("train_windows:", c.get("train_windows"), "val_windows:", c.get("val_windows"),
          "test_windows:", c.get("test_windows"), "train_seconds:", c.get("train_seconds"))
psp = f"{S}/per_seed/t19_HPTLPT_full_s42.json"
if os.path.exists(psp):
    p = json.load(open(psp))
    print("composite5:", p.get("composite5"), "converged:", p.get("converged"))
else:
    print("per_seed not yet (still running)")
