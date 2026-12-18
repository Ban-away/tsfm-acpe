# -*- coding: utf-8 -*-
"""t8 G6 试跑预检：固定划分断言/区域评测/探针/主协议（G6_划分方案§2.4）。"""
import json, os, sys
import numpy as np

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions"
SPEC = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
# 滚动归档感知：服务器ckpt可能已归档本地后删除 → 查manifest/归档标记
MANIFEST = f"{OUT}/archive_manifest.json"
_manifest = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}

def ckpt_archived_ok(tag, ckpt_path):
    try:
        if os.path.getsize(ckpt_path) > 1e6:
            return True
    except FileNotFoundError:
        pass
    key = f"G6_unseen_conditions/{tag}"
    if _manifest.get(key, {}).get("complete"):
        return True
    return os.path.exists(f"{OUT}/checkpoints/{tag}.ckpt_archived")

TAGS = sys.argv[1:]
assert TAGS, "need tags"
ARM_MAP = {"nofilm": ("full", False), "scale": ("scale", True), "shift": ("shift", True), "full": ("full", True)}
report = {}
for tag in TAGS:
    ps = json.load(open(f"{OUT}/per_seed/{tag}.json"))
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    parts = tag.split("_")   # g6_interp_full_s42
    grp, arm = parts[1], parts[2]
    G = "INTERP" if grp == "interp" else "EXTRAP"
    spec = SPEC["groups"][G]
    film_mode, use_film = ARM_MAP[arm]
    n_train = sum(v["n_train"] for v in spec["per_unit"].values())
    n_val = sum(v["n_val"] for v in spec["per_unit"].values())
    loss = np.array(ps["loss_curve"])
    checks = {
        "holdout_group": cfg["holdout"] == grp and cfg["g6_group"] == G,
        "sha256_fixed": cfg["g6_sha256"] == SPEC["sha256"],
        "train_val_counts": cfg["train_windows"] == n_train and cfg["val_windows"] == n_val,
        "region_test_count": cfg["region_test_windows"] == spec["test_region_total"],
        "npz_region_flag": "region" in z.files and int(z["region"].sum()) == spec["test_region_total"],
        "primary_is_region": ps["holdout"] == grp and ps["full_test_metrics"] is not None and ps["per_unit_region"] is not None,
        "probe_grid": (ps["probe_grid"] is not None and len(ps["probe_grid"]) == 260) if use_film else ps["probe_grid"] is None,
        "film_mode_arm": cfg["film_mode"] == film_mode and cfg["args"]["no_film"] == (not use_film),
        "head_clip_false": cfg["head_clip"] is False,
        "main_protocol": cfg["EP"] == 300 and cfg["BS"] == 64 and cfg["args"]["seed"] == int(tag.split("_s")[-1])
                         and cfg["input_norm"] == "global" and cfg["KL_WEIGHT"] == 0.001
                         and cfg["LR_ENC"] == 0.001 and cfg["LR_HEAD"] == 0.005,
        "loss_finite_decreasing": bool(np.isfinite(loss).all()) and float(loss[:10].mean()) > float(loss[-10:].mean()),
        "no_divergence": ps["converged"] and float(loss.max()) < 1e6,
        "npz_shapes": z["scores"].shape == (33692,) and z["val_scores"].shape == (n_val,),
        "threshold_recorded": ps["threshold_p99_value"] > 0,
        "train_seconds_reasonable": 300 < ps["train_seconds"] < 7200,
        "ckpt_log_exist": ckpt_archived_ok(tag, ps["checkpoint_path"]) and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0,
    }
    report[tag] = {"checks": checks, "all_ok": all(checks.values()),
                   "region_paper5_full": ps["primary_metrics"]["paper5_full"],
                   "region_auc_late": ps["primary_metrics"]["auc_late"],
                   "full_paper5_full": ps["full_test_metrics"]["paper5_full"],
                   "thr_p99": ps["threshold_p99_value"], "train_seconds": ps["train_seconds"]}
    print(tag, "ALL_OK" if all(checks.values()) else "FAIL",
          json.dumps({k: v for k, v in checks.items() if not v}))
json.dump(report, open(f"{OUT}/summary/trial_check_g6.json", "w"), ensure_ascii=False, indent=1)
_allok = all(r["all_ok"] for r in report.values())
print("TRIAL_CHECK_G6_DONE", "PASS" if _allok else "FAIL")
sys.exit(0 if _allok else 1)
