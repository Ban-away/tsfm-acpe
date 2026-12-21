# -*- coding: utf-8 -*-
"""预冻结严格航班隔离首轮固定9项清单（first42_expected.round1.json+first42_expected.json tags）。
各一次seed42,核定样本数。防后续run覆盖(round1隔离)。"""
import json, os, time
OD = "/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1"
EXPECTED = {
    "nc_DS04_full_s42": (2089, 520, 59697), "nc_DS04_no_s42": (2089, 520, 59697),
    "nc_DS07_full_s42": (1594, 398, 47484), "nc_DS07_no_s42": (1594, 398, 47484),
    "nc_DS02_full_s42": (1710, 427, 33428), "nc_DS02_no_s42": (1710, 427, 33428),
    "nc_DS02_cnnae_s42": (1710, 427, 33428),
    "t19_HPTLPT_full_s42": None, "t19_HPTLPT_no_s42": None,
}
tags = list(EXPECTED.keys())
# round1固定清单（仅首次冻结,不覆盖已有）
r1 = f"{OD}/first42_expected.round1.json"
if not os.path.exists(r1):
    json.dump({"tags": tags, "seed": 42, "expected_sample_counts": EXPECTED,
               "frozen_at": time.strftime("%F %T"), "items": {}}, open(r1, "w"), ensure_ascii=False, indent=1)
    print("round1 frozen 9 tags")
else:
    # 补全已有round1的tags为固定9项（保留已有items）
    m = json.load(open(r1))
    m["tags"] = tags; m["expected_sample_counts"] = EXPECTED
    json.dump(m, open(r1, "w"), ensure_ascii=False, indent=1)
    print("round1 tags补全9项,保留items", len(m.get("items", {})))
# 主清单tags补全9项（保留items）
mp = f"{OD}/first42_expected.json"
m = json.load(open(mp)) if os.path.exists(mp) else {"items": {}}
m["tags"] = tags; m["expected_sample_counts"] = EXPECTED; m["seed"] = 42
json.dump(m, open(mp, "w"), ensure_ascii=False, indent=1)
print("main manifest tags=9 items=", len(m.get("items", {})))
print("PREFREEZE_DONE")
