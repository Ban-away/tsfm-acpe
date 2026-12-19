# -*- coding: utf-8 -*-
"""P1-A 预检：strict-stats哈希一致/评价件/全量权重/臂标志。"""
import json, os, sys
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
TAGS = sys.argv[1:]
HASH = None
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    ss = ps.get("strict_stats") or cfg.get("strict_stats")
    if HASH is None and ss:
        HASH = ss["stats_sha256"]
    arm = tag.split("_")[1]
    ck = ps.get("checkpoint_path")
    ck_ok = False
    if ck:
        ck_ok = os.path.exists(ck) or os.path.exists(ck + ".archived") or os.path.exists(f"{OUT}/checkpoints/{tag}.ckpt_archived")
    checks = {
        "strict_stats_102900": ss and ss["n_sample_points"] == 102900,
        "stats_hash_consistent": ss and ss["stats_sha256"] == HASH,
        "p1a_eval_present": ps.get("p1a_eval") is not None and ps["p1a_eval"].get("composite5") is not None,
        "threshold_recorded": ps["p1a_eval"]["threshold_p99"] > 0,
        "converged": ps.get("converged"),
        "ckpt_full": ck_ok,
        "arm_flag": (cfg.get("args", {}).get("no_film") == (arm == "no")) if arm in ("full", "no") else True,
        "inference_samples_1": cfg.get("inference_samples", 1) == 1,
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "composite5": ps.get("composite5")}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_p1a.json", "w"), ensure_ascii=False, indent=1)
ok = all(r["all_ok"] for r in report.values())
print("TRIAL_CHECK_P1A_DONE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
