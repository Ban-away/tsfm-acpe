# -*- coding: utf-8 -*-
import os, json, re
O = "/root/autodl-tmp/code/runs/ablation_main_20261217/T19_smoke_ds"
log = open(f"{O}/logs/smoke.log", encoding="utf-8", errors="replace").read()
m = re.search(r"orig_healthy=(\d+) downsampled=(\d+) train_win=(\d+) val_win=(\d+)", log)
print("downsample line:", m.group(0) if m else "not yet")
print("log tail:", log[-300:])
print("per_seed:", os.listdir(f"{O}/per_seed") if os.path.isdir(f"{O}/per_seed") else [])
cfgp = f"{O}/configs/t19_HPTLPT_full_s42.json"
if os.path.exists(cfgp):
    c = json.load(open(cfgp))
    print("DOWNSAMPLE_META:", json.dumps(c.get("downsample_protocol", {}), ensure_ascii=False)[:300])
