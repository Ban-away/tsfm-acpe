# -*- coding: utf-8 -*-
import numpy as np, json
B = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
z = np.load(f"{B}/raw_scores/p1a_full_s42.npz")
print("npz keys:", z.files)
print("shapes:", {k: z[k].shape for k in z.files})
j = json.load(open(f"{B}/per_seed/p1a_full_s42.json"))
print("thr_value:", j.get("threshold_p99_value"), "p1a_eval thr:", j["p1a_eval"]["threshold_p99"])
print("per_unit:", list(j["p1a_eval"]["per_unit"].keys()))
print("config keys sample:", list(j.keys())[:20])
zc = np.load(f"{B}/raw_scores/p1a_cnnae_s42.npz")
print("cnnae npz keys:", zc.files)
