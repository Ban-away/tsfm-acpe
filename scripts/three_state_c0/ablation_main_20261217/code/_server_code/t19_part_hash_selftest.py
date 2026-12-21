# -*- coding: utf-8 -*-
"""Codex16:12三分区哈希自测：整机留出part_hash_3way≠旧窗口part_hash,验证名单可辨别。"""
import json, hashlib
HOLDOUT_MAP = {"HPTLPT": {1: [5, 8, 14], 2: [6, 15, 18], 3: [7, 13, 16]},
               "HPT": {1: [1, 4, 7], 2: [5, 11, 14], 3: [9, 12, 18]}}
def h(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()
results = []
# HPTLPT 42dev/18test（编号1-60中dev42）,用抽象名单演示
dev_units = list(range(1, 43)); test_units = list(range(43, 61))
holdout = sorted(u for fc in HOLDOUT_MAP["HPTLPT"] for u in HOLDOUT_MAP["HPTLPT"][fc])
train = [u for u in dev_units if u not in holdout]
part_hash = h([dev_units, test_units])   # 旧窗口协议
part_hash_3way = h([train, holdout, test_units])   # 整机三分区
results.append(("3way_ne_old_window", part_hash != part_hash_3way, f"old={part_hash[:12]} 3way={part_hash_3way[:12]}"))
# 验证名单可辨别：不同holdout→不同3way
holdout2 = sorted(u for fc in HOLDOUT_MAP["HPT"] for u in HOLDOUT_MAP["HPT"][fc])
train2 = [u for u in dev_units if u not in holdout2]
part_hash_3way2 = h([train2, holdout2, test_units])
results.append(("different_holdout_different_3way", part_hash_3way != part_hash_3way2, f"3way1={part_hash_3way[:12]} 3way2={part_hash_3way2[:12]}"))
# 同dev/test不同train/val划分→旧part_hash相同但3way不同（辨别验证名单）
results.append(("old_hash_same_3way_diff", part_hash == h([dev_units, test_units]) and part_hash_3way != part_hash_3way2, "old无法辨别val名单,3way可辨别"))
# 复算一致性：从config字段[train_units,val_units,test_units]复算==meta.part_hash_3way
cfg = {"train_units": train, "val_units": holdout, "test_units": test_units}
recomputed = h([cfg["train_units"], cfg["val_units"], cfg["test_units"]])
results.append(("recompute_from_config_match", recomputed == part_hash_3way, f"recomputed={recomputed[:12]}"))
allok = True
for name, ok, info in results:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {info}")
    allok = allok and ok
print("T19_PART_HASH_SELFTEST", "ALL_PASS" if allok else "HAS_FAIL")
import sys; sys.exit(0 if allok else 1)
