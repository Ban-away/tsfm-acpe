# -*- coding: utf-8 -*-
"""T-S5协议复核：离线重算E3 raw_scores的PR-AUC/Recall@FPR1%/平凡基线。"""
import numpy as np, json, os, glob, sys, io
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

E3_DIR = "/root/autodl-tmp/logs_results/E3_" + chr(0x5de5) + chr(0x51b5) + chr(0x5904) + chr(0x7406) + chr(0x56db) + chr(0x81c2)
OUT = "/root/autodl-tmp/logs_results/ts5_protocol_review.json"

ARMS = {"A": "none", "B": "corrected", "C": "binmean", "D": "film"}
results = {}

print("=== T-S5: 协议复核（离线，不重训）===\n")

for arm_short, arm_full in ARMS.items():
    npz_files = sorted(glob.glob(f"{E3_DIR}/raw_scores_{arm_short}_{arm_full}_seed*.npz"))
    if not npz_files:
        print(f"  Arm {arm_short}: 无npz文件")
        continue
    
    arm_results = []
    for npz_file in npz_files:
        data = np.load(npz_file, allow_pickle=True)
        seed = npz_file.split("seed")[-1].replace(".npz", "")
        
        # 尝试获取scores和labels
        keys = list(data.keys())
        scores_key = [k for k in keys if "score" in k.lower()]
        label_key = [k for k in keys if "label" in k.lower()]
        
        if not scores_key or not label_key:
            # 尝试按位置取
            if len(keys) >= 2:
                scores = data[keys[0]]
                labels = data[keys[1]]
            else:
                print(f"  Arm {arm_short} seed{seed}: npz keys={keys}, 跳过")
                continue
        else:
            scores = data[scores_key[0]]
            labels = data[label_key[0]]
        
        scores = np.nan_to_num(scores.flatten())
        labels = np.array(labels).flatten().astype(int)
        
        if len(np.unique(labels)) < 2:
            print(f"  Arm {arm_short} seed{seed}: 标签单一，跳过")
            continue
        
        p = labels.mean()
        pr_auc = average_precision_score(labels, scores)
        auc = roc_auc_score(labels, scores)
        
        # L0: 正常段P99阈值（FPR预算1%）
        normal_scores = scores[labels == 0]
        if len(normal_scores) > 0:
            thr_p99 = np.percentile(normal_scores, 99)
        else:
            thr_p99 = np.percentile(scores, 99)
        
        pred = (scores > thr_p99).astype(int)
        f1_p99 = f1_score(labels, pred, zero_division=0)
        recall_p99 = recall_score(labels, pred, zero_division=0)
        fpr = float(np.mean(scores[labels == 0] > thr_p99)) if (labels == 0).sum() > 0 else 0
        
        # L2 oracle: 测试集上最优F1
        best_f1 = 0
        best_thr = 0
        for pv in np.percentile(scores, np.arange(50, 100, 1)):
            pred_o = (scores > pv).astype(int)
            f1_o = f1_score(labels, pred_o, zero_division=0)
            if f1_o > best_f1:
                best_f1 = f1_o
                best_thr = pv
        
        # 平凡基线
        trivial_f1 = 2 * p / (1 + p) if p > 0 else 0
        random_pr_auc = p
        
        arm_results.append({
            "seed": seed,
            "p": round(p, 4),
            "pr_auc": round(pr_auc, 4),
            "auc": round(auc, 4),
            "f1_p99": round(f1_p99, 4),
            "recall_1pct": round(recall_p99, 4),
            "fpr_1pct": round(fpr, 4),
            "f1_oracle": round(best_f1, 4),
            "trivial_f1": round(trivial_f1, 4),
            "random_pr_auc": round(random_pr_auc, 4),
            "l0_l2_gap": round(best_f1 - f1_p99, 4),
        })
        
        print(f"  Arm {arm_short} seed{seed}: p={p:.3f} PR-AUC={pr_auc:.3f} AUC={auc:.3f} "
              f"F1@1%={f1_p99:.3f} Recall@1%={recall_p99:.3f} F1_oracle={best_f1:.3f} "
              f"平凡F1={trivial_f1:.3f} 自校准损失={best_f1-f1_p99:.3f}")
    
    if arm_results:
        results[arm_short] = arm_results

# 汇总
print("\n=== 汇总 ===")
print(f"{'Arm':>4} {'PR-AUC':>8} {'AUC':>8} {'F1@1%':>8} {'Recall@1%':>10} {'F1_oracle':>10} {'平凡F1':>8} {'损失':>6}")
for arm, rs in results.items():
    pr = np.mean([r["pr_auc"] for r in rs])
    au = np.mean([r["auc"] for r in rs])
    f1 = np.mean([r["f1_p99"] for r in rs])
    re = np.mean([r["recall_1pct"] for r in rs])
    fo = np.mean([r["f1_oracle"] for r in rs])
    tf = np.mean([r["trivial_f1"] for r in rs])
    gap = np.mean([r["l0_l2_gap"] for r in rs])
    print(f"{arm:>4} {pr:>8.3f} {au:>8.3f} {f1:>8.3f} {re:>10.3f} {fo:>10.3f} {tf:>8.3f} {gap:>6.3f}")

with open(OUT, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\n保存: {OUT}")
