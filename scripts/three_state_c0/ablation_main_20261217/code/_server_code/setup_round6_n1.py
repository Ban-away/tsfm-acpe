# -*- coding: utf-8 -*-
"""Codex01:43 N1 round6放行setup：独立T21_noncross_round6_N1+许可+32项唯一清单（禁改round4/5）。
仅DS03/DS05/DS06/DS08a各full/no×123/456/789/2024=32项。首种42已复核禁重复42/DS01,不放DS08c(no42失败)/T19/其他。
锁HEAD5f7c72a/p0SHA8835088/runner38ee13f6,official-split/noncross/strict-stats/p1a300不变。"""
import os, json, hashlib, time, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R6 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round6_N1"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
P0_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
RUNNER_SHA = "38ee13f647d01a115dd518971851c5e3978427cc28f60ccffe2b27bc5c072f6d"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
runner = hashlib.sha256(open(f"{S}/t21_noncross_runner.py", "rb").read()).hexdigest()
print("HEAD match=", head == VER, "p0 match=", p0 == P0_SHA, "runner match=", runner == RUNNER_SHA)
assert head == VER and p0 == P0_SHA
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{R6}/{sub}", exist_ok=True)
DS = ["DS03", "DS05", "DS06", "DS08a"]
COUNTS = {"DS03": (2202, 550, 70418), "DS05": (1594, 398, 42371), "DS06": (1594, 398, 41716), "DS08a": (2115, 527, 61663)}
SEEDS = [123, 456, 789, 2024]
rel = {"task": "t21_noncross", "datasets": DS, "arms": ["full", "no"], "seeds": SEEDS,
       "version": VER, "p0_ncm_sha256": P0_SHA, "runner_sha256": RUNNER_SHA,
       "released_by": "Codex 01:43 N1 round6 scoped release", "released_at": time.strftime("%F %T"),
       "forbid_rerun_seed42": True, "forbid_DS01": True, "forbid_DS08c": True, "forbid_T19": True,
       "protocol": "official-split/noncross/strict-stats/p1a300轮不变,与首轮同",
       "first_seed42_reviewed": {"DS03": (0.950124, 0.894141), "DS05": (0.891867, 0.801437), "DS06": (0.897204, 0.790813), "DS08a": (0.867818, 0.764857)},
       "scope_note": "仅DS03/05/06/08a full/no×123-2024=32项;禁重复42/DS01;不放DS08c(no42失败)/T19/其他"}
json.dump(rel, open(f"{R6}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tags = [f"nc_{ds}_{a}_s{seed}" for ds in DS for a in ["full", "no"] for seed in SEEDS]
man = {"tags": tags, "seeds": SEEDS, "datasets": DS, "arms": ["full", "no"],
       "expected_sample_counts": {f"nc_{ds}_{a}_s{seed}": COUNTS[ds] for ds in DS for a in ["full", "no"] for seed in SEEDS},
       "frozen_at": time.strftime("%F %T"), "round": 6, "items": {}}
json.dump(man, open(f"{R6}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
json.dump(man, open(f"{R6}/first42_expected.round6.json", "w"), ensure_ascii=False, indent=1)
print("round6 N1 32 tags, DS=", DS)
print("SETUP_ROUND6_DONE")
