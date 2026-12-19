# -*- coding: utf-8 -*-
"""t16 预检：匹配删窗信息/旧标签/区域评测/全量权重/臂标志。"""
import json, os, sys
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched"
SPEC = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
TAGS = sys.argv[1:]
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    parts = tag.split("_")  # t16_interp_full_s42
    grp, arm = parts[1], parts[2]
    G = "INTERP" if grp == "interp" else "EXTRAP"
    md = ps.get("matched_drop") or cfg.get("matched_drop")
    ck = ps.get("checkpoint_path")
    ck_ok = ck and (os.path.exists(ck) or os.path.exists(f"{OUT}/checkpoints/{tag}.ckpt_archived"))
    checks = {
        "matched_drop_info": md and md["n_dropped"] == SPEC["groups"][G]["train_removed"] and md["drop_seed"] == 20261219,
        "region_eval": ps.get("full_test_metrics") is not None and ps.get("per_unit_region") is not None,
        "region_count": cfg.get("region_test_windows") == SPEC["groups"][G]["test_region_total"],
        "head_clip_false": cfg["head_clip"] is False,
        "arm_flag": cfg["args"]["no_film"] == (arm == "nofilm"),
        "converged": ps.get("converged"),
        "ckpt_full": ck_ok,
        "legacy_labels": "legacy" in open(f"{OUT}/logs/{tag}.log").read()[:2000],
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "region_paper5_full": ps["primary_metrics"]["paper5_full"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_t16.json", "w"), ensure_ascii=False, indent=1)
ok = all(r["all_ok"] for r in report.values())
print("TRIAL_CHECK_T16_DONE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
