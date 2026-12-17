# -*- coding: utf-8 -*-
"""t1: restoreIN 5种子归档核验（任务书 0.8627±0.0062，晚段AUC，max口径）。"""
import json, os, glob
import numpy as np

RES = "/root/autodl-tmp/code/runs/full_validation"
FILES = {
    42:   f"{RES}/ablation_unified_v3_gpu1.json",
    123:  f"{RES}/ablation_unified_v3_gpurIN_s123.json",
    456:  f"{RES}/ablation_unified_v3_gpurIN_s456.json",
    789:  f"{RES}/ablation_unified_v3_gpurIN_s789.json",
    2024: f"{RES}/ablation_unified_v3_gpurIN_s2024.json",
}
EXPECT_CFG = {"W": 60, "STR": 60, "EP": 300, "BS": 64, "LATENT": 64, "BETA": 0.001,
              "WD": 0.001, "LR_ENC": 0.001, "LR_HEAD": 0.005, "GRAD_CLIP": 1.0,
              "LOSS_TYPE": "mae", "DROP": 0.2}

rows = []
for seed, path in FILES.items():
    d = json.load(open(path))
    r = d["restoreIN"]
    cfg = r["config"]
    cfg_ok = all(cfg.get(k) == v for k, v in EXPECT_CFG.items()) and cfg.get("seed") == seed
    m99 = r["all_scores"]["max_P99"]
    rows.append({
        "seed": seed, "file": os.path.basename(path),
        "config_matches_main": cfg_ok,
        "enable_in(实例归一化保留)": r.get("enable_in"),
        "use_film": r.get("use_film"), "use_vae": r.get("use_vae"),
        "auc_late_max": m99["auc_late"], "auc_full_max": m99["auc_full"],
        "score_type": m99["score"], "threshold": m99["threshold"],
        "has_pr_auc": "pr_auc" in m99,
        "final_loss": r.get("final_loss"),
        "npz_exists": os.path.exists(path.replace(".json", ".npz")),
    })

a = np.array([r["auc_late_max"] for r in rows])
mean = float(a.mean()); sd1 = float(a.std(ddof=1)); sd0 = float(a.std(ddof=0))
summary = {
    "per_seed": rows,
    "auc_late_mean": mean, "auc_late_std_sample_ddof1": sd1, "auc_late_std_pop_ddof0": sd0,
    "taskbook_value": "0.8627±0.0062",
    "mean_matches_0.8627": abs(mean - 0.8627) < 5e-5,
    "std_matches_0.0062_ddof0": abs(sd0 - 0.0062) < 5e-5,
    "std_note": "任务书±0.0062为总体std(ddof=0)口径；样本std(ddof=1)=%.4f。新汇总统一用样本std并标注。" % sd1,
    "pr_auc_available": any(r["has_pr_auc"] for r in rows),
    "raw_npz_available": any(r["npz_exists"] for r in rows),
    "conclusion": "",
}
# 配对差核验：寻找主配置 ID 臂（同 v3 协议）
id_files = sorted(glob.glob(f"{RES}/ablation_unified_v3*.json"))
id_seeds = {}
for f in id_files:
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for exp, r in d.items():
        if exp in ("ID", "id", "main", "full", "IdentityNorm") and isinstance(r, dict):
            s = r.get("config", {}).get("seed")
            if s in FILES and "all_scores" in r:
                id_seeds[s] = {"file": os.path.basename(f), "exp": exp,
                               "auc_late_max": r["all_scores"]["max_P99"]["auc_late"]}
summary["id_arm_candidates"] = id_seeds
if len(id_seeds) == 5:
    diffs = np.array([id_seeds[s]["auc_late_max"] for s in FILES]) - a
    summary["paired_diff_ID_minus_restoreIN"] = {
        "per_seed": {str(s): float(id_seeds[s]["auc_late_max"] - next(r["auc_late_max"] for r in rows if r["seed"] == s)) for s in FILES},
        "mean": float(diffs.mean()), "std_ddof1": float(diffs.std(ddof=1)), "std_ddof0": float(diffs.std(ddof=0)),
        "taskbook": "0.1204±0.0034",
    }
ok = summary["mean_matches_0.8627"] and summary["std_matches_0.0062_ddof0"] and all(r["config_matches_main"] for r in rows)
summary["conclusion"] = ("核验通过：5种子晚段AUC(max)均值%.4f与任务书0.8627一致，±0.0062为ddof=0口径；"
                         "配置与主协议一致(EP300/W60/STR60/BS64)。" % mean) if ok else "核验失败，见per_seed"
if not summary["pr_auc_available"]:
    summary["conclusion"] += " 归档缺PR-AUC且无raw npz，无法复算PR-AUC；主比较仅用晚段AUC（与任务书§5.2一致）。"
print(json.dumps(summary, ensure_ascii=False, indent=1))
out = "/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity/summary/restoreIN_archive_verification.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(summary, open(out, "w"), ensure_ascii=False, indent=1)
print("saved:", out)
