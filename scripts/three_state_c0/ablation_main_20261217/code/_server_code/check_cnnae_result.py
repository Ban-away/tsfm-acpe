# -*- coding: utf-8 -*-
import json, os
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
cp = f"{OD}/configs/nc_DS02_cnnae_s42.json"
if os.path.exists(cp):
    c = json.load(open(cp))
    print("CNN-AE config: train/val/test=", c.get("train_windows"), c.get("val_windows"), c.get("test_windows"),
          "test_units=", c.get("test_units"), "noncross=", c.get("noncross_flight"))
    print("CNN-AE key_check=", json.dumps(c.get("key_check"), ensure_ascii=False)[:200])
ps = json.load(open(f"{OD}/per_seed/nc_DS02_cnnae_s42.json"))
print("CNN-AE per_seed: converged=", ps.get("converged"), "composite5=", ps.get("composite5"), "test_windows=", ps.get("test_windows"))
m = json.load(open(f"{OD}/first42_expected.json"))
print("manifest CNN-AE entry=", "nc_DS02_cnnae_s42" in m.get("items", {}), "tags_n=", len(m.get("tags", [])))
mv = f"{OD}/summary/cnnae_manual_verify.json"
if os.path.exists(mv):
    print("manual_verify=", open(mv).read())
print("--- terminal count ---")
TAGS = ["nc_DS04_full_s42","nc_DS04_no_s42","nc_DS07_full_s42","nc_DS07_no_s42","nc_DS02_full_s42","nc_DS02_no_s42","nc_DS02_cnnae_s42","t19_HPTLPT_full_s42","t19_HPTLPT_no_s42"]
term = [t for t in TAGS if os.path.exists(f"{OD}/per_seed/{t}.json") or os.path.exists(f"{OD}/per_seed/{t}.FAILED.json")]
print("terminal", len(term), "/9:", term)
