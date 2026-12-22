# -*- coding: utf-8 -*-
"""T34 CNN-AE setup：T34_cnnae目录+用户授权最后一轮许可+65项清单+CPU预检窗数。"""
import os, sys, json, hashlib, time, subprocess
sys.path.insert(0, "/root/autodl-tmp/code/src")
S = "/root/autodl-tmp/code/scripts/three_state_c0"
T34 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T34_cnnae"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"; P0 = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
print("HEAD match=", head == VER, "p0 match=", p0 == P0)
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{T34}/{sub}", exist_ok=True)
NC = ["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
AG = ["HPTLPT", "HPT", "LPCHPC", "HPC", "ALL"]; SEEDS = [42, 123, 456, 789, 2024]
rel = {"task": "t34_cnnae", "authorization_source": "user_explicit_final_round", "codex_release": False,
       "nc_subsets": NC, "ag_variants": AG, "seeds": SEEDS, "n_positions": 65, "version": VER, "p0_ncm_sha256": P0,
       "released_at": time.strftime("%F %T"), "protocol": "复用DS02不跨航班CNN-AE结构训练协议,各自分区索引,严禁DS02默认,DS02复用不重跑,不重跑Chronos",
       "scope": "N-CMAPSS8子集×5=40+AGTF30五变体×5=25=65,失败留证FAILED不补种"}
json.dump(rel, open(f"{T34}/USER_AUTHORIZED_RESERVE", "w"), ensure_ascii=False, indent=1)
tags = [f"t34_cnnae_{s}_s{seed}" for s in NC + AG for seed in SEEDS]
man = {"tags": tags, "nc_subsets": NC, "ag_variants": AG, "seeds": SEEDS, "n_items": 65, "frozen_at": time.strftime("%F %T"), "items": {}}
json.dump(man, open(f"{T34}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
print("T34 65 tags (NC40+AG25)")
print("SETUP_T34_DONE")
