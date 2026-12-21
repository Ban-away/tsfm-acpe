# -*- coding: utf-8 -*-
import json, os
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
# nc_DS02_full config test_windows
cfg = json.load(open(f"{OD}/configs/nc_DS02_full_s42.json"))
print("nc_DS02_full: train_windows=", cfg.get("train_windows"), "val_windows=", cfg.get("val_windows"),
      "test_windows=", cfg.get("test_windows"), "test_units=", cfg.get("test_units"))
print("nc_DS02_full stats_hash=", (cfg.get("strict_stats") or {}).get("stats_sha256"))
# CNN-AE log
lp = f"{OD}/logs/sched_nc_DS02_cnnae_s42.log"
if os.path.exists(lp):
    print("--- CNN-AE log ---")
    print(open(lp, encoding="utf-8", errors="replace").read()[-800:])
# CNN-AE config if produced
cp = f"{OD}/configs/nc_DS02_cnnae_s42.json"
print("CNN-AE config exists:", os.path.exists(cp))
print("CNN-AE per_seed exists:", os.path.exists(f"{OD}/per_seed/nc_DS02_cnnae_s42.json"))
print("CNN-AE FAILED exists:", os.path.exists(f"{OD}/per_seed/nc_DS02_cnnae_s42.FAILED.json"))
