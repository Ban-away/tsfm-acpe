# -*- coding: utf-8 -*-
"""DS02 round3 setup（Codex14:51正式放行12项）：核p0/p1a_cnnae SHA+隔离目录+限定许可+12项清单。
full/no/CNN-AE seed42复用,追加3臂×123/456/789/2024=12项。CNN-AE键核对同种子full(非s42)。"""
import os, json, hashlib, time, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R3 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round3_DS02"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
P0_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
P1A_SHA = "331151bd7409a154a080b66d627d5b9cda9d81a1412894357bf80debcb7e9a39"
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
p1a = hashlib.sha256(open(f"{S}/p1a_cnnae.py", "rb").read()).hexdigest()
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("p0 SHA match=", p0 == P0_SHA, "p1a_cnnae SHA match=", p1a == P1A_SHA, "HEAD match=", head == VER)
assert p0 == P0_SHA and p1a == P1A_SHA and head == VER
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{R3}/{sub}", exist_ok=True)
rel = {"task": "t21_noncross", "datasets": ["DS02"], "arms": ["full", "no", "cnnae"],
       "seeds": [123, 456, 789, 2024], "version": VER, "p0_ncm_sha256": P0_SHA, "p1a_cnnae_sha256": P1A_SHA,
       "released_by": "Codex 14:51 DS02 formal release", "released_at": time.strftime("%F %T"),
       "forbid_rerun_seed42": True, "protocol": "DS02含u20 1710/427/33428 noncross strict-stats",
       "cnnae_key_check": "同种子full真实结果( nc_DS02_full_s{seed}),勿引用s42",
       "scope_note": "仅DS02 full/no/cnnae×123/456/789/2024=12项;seed42复用不重跑;其他不放行"}
json.dump(rel, open(f"{R3}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tags = [f"nc_DS02_{arm}_s{seed}" for arm in ["full", "no", "cnnae"] for seed in [123, 456, 789, 2024]]
manifest = {"tags": tags, "seeds": [123, 456, 789, 2024], "datasets": ["DS02"], "arms": ["full", "no", "cnnae"],
            "expected_sample_counts": {t: (1710, 427, 33428) for t in tags},
            "frozen_at": time.strftime("%F %T"), "round": 3, "items": {}}
json.dump(manifest, open(f"{R3}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
json.dump(manifest, open(f"{R3}/first42_expected.round3.json", "w"), ensure_ascii=False, indent=1)
print("round3 DS02 manifest frozen 12 tags:", tags)
print("SETUP_ROUND3_DONE")
