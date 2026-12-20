# -*- coding: utf-8 -*-
import json, os
V = "/root/autodl-tmp/code/runs/ablation_main_20261217/T22_verify_rng"
print("--- log tail ---")
print(open(f"{V}/logs/ds02_verify.log").read()[-600:])
p = f"{V}/per_seed/t22_s42_DS02.json"
if os.path.exists(p):
    d = json.load(open(p))
    print("scoring_pass:", d["scoring_pass"], "reproduction_status:", d["reproduction_status"],
          "cal_hs_all_healthy:", d["cal_hs_all_healthy"], "rng_seed:", d["inference_rng_seed"])
    print("self_check:", json.dumps(d["self_check"], ensure_ascii=False))
else:
    print("rec not yet written")
