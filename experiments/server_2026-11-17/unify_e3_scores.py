# -*- coding: utf-8 -*-
"""从E3 raw_scores补算PR-AUC，统一所有得分为(F1+PR-AUC+AUC+Prec+(1-FPR))/5。"""
import sys, io, json, os, glob, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

e3_dir = glob.glob("/root/autodl-tmp/logs_results/E3_*/")[0]
OUT = "/root/autodl-tmp/logs_results"

results = {}
for arm in ["A_none", "B_corrected", "C_binmean", "D_film"]:
    for seed in [42, 123, 456]:
        npz_path = os.path.join(e3_dir, f"raw_scores_{arm}_seed{seed}.npz")
        json_path = os.path.join(e3_dir, f"e3_{arm}_seed{seed}.json")
        
        if not os.path.exists(npz_path) or not os.path.exists(json_path):
            log(f"SKIP: {arm} s{seed} (file not found)")
            continue
            
        npz = np.load(npz_path)
        r = json.load(open(json_path))
        bm = r.get("best_metrics", {})
        
        # 合并所有机组的分数和标签
        all_scores = []; all_labels = []
        for key in npz.keys():
            if key.startswith("scores_"):
                unit = key.replace("scores_", "")
                scores = npz[key]
                labels = npz[f"labels_{unit}"]
                all_scores.append(scores)
                all_labels.append(labels)
        
        all_scores = np.concatenate(all_scores)
        all_labels = np.concatenate(all_labels).astype(int)
        
        # 补算PR-AUC
        pr_auc = average_precision_score(all_labels, all_scores)
        auc_full = roc_auc_score(all_labels, all_scores)
        
        # 从best_metrics取其他指标
        f1 = bm.get("f1", 0)
        prec = bm.get("prec", 0)
        fpr = bm.get("fpr", 0)
        auc_late = bm.get("auc_late", 0)
        
        # 统一公式: (F1 + PR-AUC + AUC + Precision + (1-FPR)) / 5
        # AUC用auc_late（晚段AUC，更合理）
        unified_score = (f1 + pr_auc + auc_late + prec + (1 - fpr)) / 5
        
        # 也计算用auc_full的版本
        unified_score_full = (f1 + pr_auc + auc_full + prec + (1 - fpr)) / 5
        
        log(f"{arm} s{seed}: F1={f1:.4f} PR={pr_auc:.4f} AUC_late={auc_late:.4f} AUC_full={auc_full:.4f} Prec={prec:.4f} FPR={fpr:.4f}")
        log(f"  UNIFIED(late)={unified_score:.4f} UNIFIED(full)={unified_score_full:.4f}")
        
        results[f"{arm}_s{seed}"] = {
            "arm": arm, "seed": seed,
            "f1": round(f1, 4), "pr_auc": round(pr_auc, 4),
            "auc_late": round(auc_late, 4), "auc_full": round(auc_full, 4),
            "precision": round(prec, 4), "fpr": round(fpr, 4),
            "unified_score_late": round(unified_score, 4),
            "unified_score_full": round(unified_score_full, 4),
        }

# 汇总各臂的均值
log("\n=== 各臂均值(统一公式) ===")
for arm in ["A_none", "B_corrected", "C_binmean", "D_film"]:
    arm_results = [v for k, v in results.items() if v["arm"] == arm]
    if arm_results:
        mean_late = np.mean([v["unified_score_late"] for v in arm_results])
        mean_full = np.mean([v["unified_score_full"] for v in arm_results])
        std_late = np.std([v["unified_score_late"] for v in arm_results])
        log(f"  {arm}: UNIFIED_late={mean_late:.4f}+/-{std_late:.4f} UNIFIED_full={mean_full:.4f} (n={len(arm_results)})")

with open(f"{OUT}/e3_unified_scores.json", "w") as f:
    json.dump(results, f, indent=2)
log("\nSaved: e3_unified_scores.json")
log("DONE")
