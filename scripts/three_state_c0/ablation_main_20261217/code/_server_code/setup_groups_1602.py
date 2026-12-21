# -*- coding: utf-8 -*-
"""Codex16:02建独立队列：①T19整机隔离10项(5变体×full/no seed42)②N1其余6份12项(full/no seed42)。
独立目录+限定许可+清单+核定窗数。版本5f7c72a+p0SHA8835088。禁扩种(仅42须Codex分组审过才扩)。"""
import os, json, hashlib, time, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
BASE = "/root/autodl-tmp/code/runs/ablation_main_20261217"
VER = "5f7c72a497b670d354c66438eedcc45de47376b5"
P0_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
p0 = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
assert head == VER and p0 == P0_SHA, (head, p0)
def mkdirs(d):
    for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
        os.makedirs(f"{d}/{sub}", exist_ok=True)
# ① T19整机隔离
T19D = f"{BASE}/T19_unit_holdout"; mkdirs(T19D)
T19_EXPECT = {"HPTLPT": (1669, 457, 194143), "HPT": (1670, 454, 181970), "LPCHPC": (1670, 457, 229675),
              "HPC": (1673, 454, 208923), "ALL": (1665, 458, 216902)}
T19_HOLDOUT = {"HPTLPT": {1: [5,8,14], 2: [6,15,18], 3: [7,13,16]}, "HPT": {1: [1,4,7], 2: [5,11,14], 3: [9,12,18]},
               "LPCHPC": {1: [1,4,7], 2: [2,8,11], 3: [6,9,12]}, "HPC": {1: [3,6,9], 2: [4,7,13], 3: [2,5,8]},
               "ALL": {1: [9,15,18], 2: [10,13,16], 3: [2,5,8]}}
rel19 = {"task": "t19_unit_holdout", "variants": list(T19_EXPECT), "arms": ["full", "no"], "seeds": [42],
         "version": VER, "p0_ncm_sha256": P0_SHA, "released_by": "Codex 16:02 T19整机隔离核定10项",
         "released_at": time.strftime("%F %T"), "forbid_other_seeds": True,
         "protocol": "整机留出Fc前3台验证其余训练33/9/18互斥,冻结原抽样seed20261220每台51,原网格59起步长60,先固定归属再筛同航班+wt1不补抽,统计仅训练P99仅健康验证测试不动",
         "holdout_map": T19_HOLDOUT, "scope_note": "仅5变体×full/no seed42各一次=10项,HPTLPT先其余独立预检顺接;保留旧结果作敏感性;扩种须Codex分组独立审过"}
json.dump(rel19, open(f"{T19D}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tags19 = [f"t19_{v}_{a}_s42" for v in T19_EXPECT for a in ["full", "no"]]
man19 = {"tags": tags19, "seed": 42, "expected_sample_counts": {f"t19_{v}_{a}_s42": T19_EXPECT[v] for v in T19_EXPECT for a in ["full", "no"]},
         "holdout_map": T19_HOLDOUT, "frozen_at": time.strftime("%F %T"), "items": {}}
json.dump(man19, open(f"{T19D}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
print("T19_unit_holdout 10 tags:", tags19)
# ② N1其余6份round4
N1D = f"{BASE}/T21_noncross_round4_N1"; mkdirs(N1D)
N1_EXPECT = {"DS01": (1532, 382, 45245), "DS03": (2202, 550, 70418), "DS05": (1594, 398, 42371),
             "DS06": (1594, 398, 41716), "DS08a": (2115, 527, 61663), "DS08c": (2089, 522, 35057)}
relN1 = {"task": "t21_noncross", "datasets": list(N1_EXPECT), "arms": ["full", "no"], "seeds": [42],
         "version": VER, "p0_ncm_sha256": P0_SHA, "released_by": "Codex 16:02 N1其余6份独立批准12项",
         "released_at": time.strftime("%F %T"), "forbid_other_seeds": True,
         "protocol": "显式--official-split,原测试网格119先冻原20%再筛strict-stats P1A同前",
         "scope_note": "仅DS01/03/05/06/08a/08c×full/no seed42各一次=12项;不复用DS04/07批量许可;扩种须Codex分组独立审过"}
json.dump(relN1, open(f"{N1D}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
tagsN1 = [f"nc_{ds}_{a}_s42" for ds in N1_EXPECT for a in ["full", "no"]]
manN1 = {"tags": tagsN1, "seed": 42, "expected_sample_counts": {f"nc_{ds}_{a}_s42": N1_EXPECT[ds] for ds in N1_EXPECT for a in ["full", "no"]},
         "frozen_at": time.strftime("%F %T"), "items": {}}
json.dump(manN1, open(f"{N1D}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
print("N1 round4 12 tags:", tagsN1)
print("SETUP_GROUPS_1602_DONE")
