# -*- coding: utf-8 -*-
"""T21 round2 setup：核p0_ncm SHA256+建隔离目录+CODEX_RELEASED限范围许可+预冻结16项清单+DS02 config修订记录。"""
import os, json, hashlib, time, subprocess
S = "/root/autodl-tmp/code/scripts/three_state_c0"
R1 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
R2 = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round2"
EXPECT_SHA = "8835088426e6e3506442bb8df619858c19fdc889b954e8a683cb5d123e0b8e23"
COMMIT = "ea964b3279a29aad41cdd202c6c7cabb28e8d5c0"
# 核p0_ncm SHA256
actual = hashlib.sha256(open(f"{S}/p0_ncm.py", "rb").read()).hexdigest()
print("p0_ncm SHA256 actual=", actual)
print("SHA_MATCH=", actual == EXPECT_SHA)
assert actual == EXPECT_SHA, f"p0_ncm SHA不符 actual={actual}"
head = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
print("HEAD=", head, "HEAD_MATCH=", head == COMMIT)
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed", "summary"]:
    os.makedirs(f"{R2}/{sub}", exist_ok=True)
# CODEX_RELEASED限范围许可
rel = {"task": "t21_noncross", "datasets": ["DS04", "DS07"], "arms": ["full", "no"],
       "seeds": [123, 456, 789, 2024], "version": COMMIT, "p0_ncm_sha256": EXPECT_SHA,
       "released_by": "Codex 14:22 formal scoped release", "released_at": time.strftime("%F %T"),
       "forbid_rerun_seed42": True, "scope_note": "仅t21_noncross DS04/DS07 full/no×123/456/789/2024=16项;其他任务/子集/T19/DS02不放行"}
json.dump(rel, open(f"{R2}/CODEX_RELEASED", "w"), ensure_ascii=False, indent=1)
# 预冻结16项清单
tags = [f"nc_{ds}_{arm}_s{seed}" for ds in ["DS04", "DS07"] for arm in ["full", "no"] for seed in [123, 456, 789, 2024]]
EXPECTED = {"DS04": (2089, 520, 59697), "DS07": (1594, 398, 47484)}
manifest = {"tags": tags, "seeds": [123, 456, 789, 2024], "datasets": ["DS04", "DS07"],
            "expected_sample_counts": {f"nc_{ds}_{arm}_s{seed}": EXPECTED[ds] for ds in ["DS04", "DS07"] for arm in ["full", "no"] for seed in [123, 456, 789, 2024]},
            "frozen_at": time.strftime("%F %T"), "round": 2, "items": {}}
json.dump(manifest, open(f"{R2}/first42_expected.json", "w"), ensure_ascii=False, indent=1)
json.dump(manifest, open(f"{R2}/first42_expected.round2.json", "w"), ensure_ascii=False, indent=1)
print("round2 manifest frozen 16 tags")
# DS02 full config修订记录（保留原始+哈希,另记修订原因,禁仅覆写历史）
cfgp = f"{R1}/configs/nc_DS02_full_s42.json"
cur_hash = hashlib.sha256(open(cfgp, "rb").read()).hexdigest()
m1 = json.load(open(f"{R1}/first42_expected.json"))
orig_hash = (m1.get("items", {}).get("nc_DS02_full_s42") or {}).get("config_hash")
rev = {"file": cfgp, "original_config_hash_in_manifest": orig_hash, "current_config_hash": cur_hash,
       "revision_reason": "补test_windows字段(原config未写=None,从per_seed权威值33428补);仅test_windows字段差异,训练代码/数据/划分/统计不变",
       "revised_at": time.strftime("%F %T"), "note": "保留原始config_hash记录于manifest,修订另记;禁止仅覆写历史"}
json.dump(rev, open(f"{R1}/summary/ds02_full_config_revision.json", "w"), ensure_ascii=False, indent=1)
print("DS02 config revision recorded: orig_hash=", orig_hash, "cur_hash=", cur_hash)
print("SETUP_ROUND2_DONE")
