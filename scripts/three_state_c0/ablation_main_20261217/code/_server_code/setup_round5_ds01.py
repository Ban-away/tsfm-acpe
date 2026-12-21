# -*- coding: utf-8 -*-
"""Codex23:35 DS01-005限范围放行setup：独立目录T21_noncross_round5_DS01+许可+8项唯一清单（禁改round4）。
仅DS01 full/no×123/456/789/2024=8项,42已成功禁重跑。锁定HEAD5f7c72a/p0SHA8835088/runner38ee13f6,
首轮同分窗(官方dev1-6 test7-10,网格119先冻原20%再筛nc)/严格统计/推理协议。"""
import os, json, hashlib, time, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R5 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round5_DS01"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
P0_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
RUNNER_SHA = "38ee13f647d01a115dd518971851c5e3978427cc28f60ccffe2b27bc5c072f6d"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
runner = hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest()
print("HEAD match=", head == VER, "p0 match=", p0 == P0_SHA, "runner match=", runner == RUNNER_SHA)
assert head == VER and p0 == P0_SHA, (head, p0)
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{R5}/{sub}", exist_ok=True)
rel = {"task": "t21_noncross", "datasets": ["DS01"], "arms": ["full", "no"], "seeds": [123, 456, 789, 2024],
       "version": VER, "p0_ncm_sha256": P0_SHA, "runner_sha256": RUNNER_SHA,
       "released_by": "Codex 23:35 DS01-005 scoped release", "released_at": time.strftime("%F %T"),
       "forbid_rerun_seed42": True, "protocol": "DS01官方dev1-6 test7-10,网格119先冻原20%再筛nc,严格统计,推理采样1,与首轮同",
       "scope_note": "仅DS01 full/no×123/456/789/2024=8项;42已成功禁重跑;不得扩其他子集;DS08a/T19未放行"}
json.dump(rel, open(f"{R5}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tags = [f"nc_DS01_{a}_s{seed}" for a in ["full", "no"] for seed in [123, 456, 789, 2024]]
man = {"tags": tags, "seeds": [123, 456, 789, 2024], "datasets": ["DS01"], "arms": ["full", "no"],
       "expected_sample_counts": {t: (1532, 382, 45245) for t in tags},
       "frozen_at": time.strftime("%F %T"), "round": 5, "items": {}}
json.dump(man, open(f"{R5}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
json.dump(man, open(f"{R5}/first42_expected.round5.json", "w"), ensure_ascii=False, indent=1)
print("round5 DS01 8 tags:", tags)
print("SETUP_ROUND5_DONE")
