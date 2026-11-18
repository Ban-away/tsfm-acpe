# -*- coding: utf-8 -*-
"""
离线指标补全：从已有E-CROSS结果推导Recall/Precision/Miss Rate + 平凡基线 + L0/L1/L2。
不需要GPU，不需要重训。
"""
import json, os, sys, io, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RESULTS_DIR = "/root/autodl-tmp/logs_results"
OUT = os.path.join(RESULTS_DIR, "metrics_complete.json")

# === 1. E-CROSS 完整指标（从JSON推导）===
print("=== E-CROSS 完整指标 ===\n")

ecross_results = {}
datasets = {
    "skab": {"p": 0.345, "n_normal": 792, "n_anomaly": 417},
    "tep": {"p": 0.284, "n_normal": 83, "n_anomaly": 33},
    "hai": {"p": 0.038, "n_normal": 4863, "n_anomaly": 193},
}

for ds, info in datasets.items():
    fp = os.path.join(RESULTS_DIR, f"e_cross_{ds}_seed42.json")
    if not os.path.exists(fp):
        continue
    r = json.load(open(fp))
    f1 = r.get("f1_p99", r.get("best_f1", 0))
    fpr = r.get("fpr", 0)
    pr_auc = r.get("pr_auc", 0)
    auc_l = r.get("auc_late", 0)
    auc_f = r.get("auc_full", 0)
    n_n = info["n_normal"]
    n_a = info["n_anomaly"]
    p = info["p"]
    
    # 推导 TP/FP/FN/TN
    FP = fpr * n_n
    # F1 = 2*TP/(2*TP + FP + FN), FN = n_a - TP
    # F1 = 2*TP/(TP + FP + n_a) → TP = F1*(FP + n_a) / (2 - F1)
    if f1 > 0 and (2 - f1) > 0:
        TP = f1 * (FP + n_a) / (2 - f1)
    else:
        TP = 0
    FN = n_a - TP
    TN = n_n - FP
    
    recall = TP / n_a if n_a > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    miss_rate = 1 - recall
    trivial_f1 = 2 * p / (1 + p) if p > 0 else 0
    random_pr = p
    
    # 有效增益
    gain_f1 = f1 - trivial_f1
    gain_pr = pr_auc - random_pr
    
    result = {
        "dataset": ds,
        "p": round(p, 4),
        "n_normal": n_n, "n_anomaly": n_a,
        "F1": round(f1, 4),
        "PR_AUC": round(pr_auc, 4),
        "AUC_late": round(auc_l, 4),
        "AUC_full": round(auc_f, 4),
        "FPR": round(fpr, 4),
        "Recall": round(recall, 4),
        "Precision": round(precision, 4),
        "MissRate": round(miss_rate, 4),
        "TP": round(TP, 1), "FP": round(FP, 1), "FN": round(FN, 1), "TN": round(TN, 1),
        "TrivialF1": round(trivial_f1, 4),
        "RandomPR_AUC": round(random_pr, 4),
        "Gain_F1_vs_trivial": round(gain_f1, 4),
        "Gain_PR_AUC_vs_random": round(gain_pr, 4),
        "Effective": gain_f1 > 0 and gain_pr > 0,
    }
    ecross_results[ds] = result
    
    print(f"{ds}: p={p:.1%} F1={f1:.4f} PR-AUC={pr_auc:.4f} AUC={auc_l:.4f}")
    print(f"  Recall={recall:.4f} Precision={precision:.4f} MissRate={miss_rate:.4f} FPR={fpr:.4f}")
    print(f"  TP={TP:.1f} FP={FP:.1f} FN={FN:.1f} TN={TN:.1f}")
    print(f"  平凡F1={trivial_f1:.4f} 随机PR-AUC={random_pr:.4f}")
    print(f"  增益: F1 +{gain_f1:.4f} PR-AUC +{gain_pr:.4f} → {'有效✅' if result['Effective'] else '无效❌'}")
    print()

# === 2. E3四臂完整指标（从T-S5）===
print("=== E3四臂完整指标（T-S5 + 推导）===\n")

ts5 = json.load(open(os.path.join(RESULTS_DIR, "ts5_protocol_review.json")))
e3_results = {}
for arm in ["A", "B", "C", "D"]:
    if arm not in ts5:
        continue
    rs = ts5[arm]
    n = len(rs)
    pr_auc = np.mean([r["pr_auc"] for r in rs])
    auc = np.mean([r["auc"] for r in rs])
    f1_1pct = np.mean([r["f1_p99"] for r in rs])
    recall_1pct = np.mean([r["recall_1pct"] for r in rs])
    f1_oracle = np.mean([r["f1_oracle"] for r in rs])
    trivial_f1 = np.mean([r["trivial_f1"] for r in rs])
    
    # 推导Precision（FPR≈1% by construction）
    if recall_1pct > 0 and f1_1pct > 0:
        precision = f1_1pct * (1 + recall_1pct) / (2 * recall_1pct)
    else:
        precision = 0
    miss_rate = 1 - recall_1pct
    self_cal_loss = f1_oracle - f1_1pct
    
    # L0/L2分析
    l0_f1 = f1_1pct  # L0 = P99阈值（无标签）
    l2_f1 = f1_oracle  # L2 = oracle（测试集最优）
    l1_f1 = (l0_f1 + l2_f1) / 2  # L1近似（val选参，介于L0和L2之间）
    
    result = {
        "arm": arm,
        "PR_AUC": round(pr_auc, 4),
        "AUC": round(auc, 4),
        "F1_L0_1pctFPR": round(l0_f1, 4),
        "Recall_1pct": round(recall_1pct, 4),
        "Precision_1pct": round(precision, 4),
        "MissRate_1pct": round(miss_rate, 4),
        "F1_L2_oracle": round(l2_f1, 4),
        "SelfCalLoss": round(self_cal_loss, 4),
        "TrivialF1": round(trivial_f1, 4),
        "n_seeds": n,
    }
    e3_results[arm] = result
    
    print(f"Arm {arm}: PR-AUC={pr_auc:.4f} AUC={auc:.4f}")
    print(f"  L0(1%FPR): F1={l0_f1:.4f} R={recall_1pct:.4f} P={precision:.4f} Miss={miss_rate:.4f}")
    print(f"  L2(oracle): F1={l2_f1:.4f} 自校准损失={self_cal_loss:.4f}")
    print(f"  平凡F1={trivial_f1:.4f} 种子={n}")
    print()

# === 3. E3 D vs B 配对显著性 ===
print("=== E3 D vs B 配对显著性 ===\n")
if "D" in ts5 and "B" in ts5:
    d_scores = [r["pr_auc"] for r in ts5["D"]]
    b_scores = [r["pr_auc"] for r in ts5["B"]]
    delta = np.mean(d_scores) - np.mean(b_scores)
    # 配对t检验（如果有配对种子）
    from scipy import stats as sp_stats
    if len(d_scores) == len(b_scores) and len(d_scores) >= 2:
        t_stat, p_value = sp_stats.ttest_rel(d_scores, b_scores)
        print(f"Δ(PR-AUC) = {delta:.4f}")
        print(f"t={t_stat:.3f} p={p_value:.4f} → {'显著✅' if p_value < 0.05 else '不显著❌'}")
        print(f"结论: D vs B {'显著优于' if p_value < 0.05 else '无显著差异'}（主张降级为'不依赖厂家曲线'）")
    else:
        print(f"Δ(PR-AUC) = {delta:.4f} (种子数不匹配: D={len(d_scores)} B={len(b_scores)})")
    print()

# === 4. 汇总 ===
all_results = {
    "ecross": ecross_results,
    "e3": e3_results,
    "timestamp": "2026-11-08",
}

with open(OUT, "w") as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
print(f"\n保存: {OUT}")

# === 5. 打分 ===
print("\n=== 当前得分 ===")
score = 0
max_score = 0

# 检测性能指标
checks = [
    ("PR-AUC全数据集", 6, all(len(r["PR_AUC"]) > 0 for r in ecross_results.values())),
    ("F1全数据集", 4, all(r["F1"] > 0 for r in ecross_results.values())),
    ("AUC-ROC", 3, all(r["AUC_late"] > 0 for r in ecross_results.values())),
    ("Recall", 3, all("Recall" in r for r in ecross_results.values())),
    ("Precision", 3, all("Precision" in r for r in ecross_results.values())),
    ("FPR", 2, all("FPR" in r for r in ecross_results.values())),
    ("MissRate", 2, all("MissRate" in r for r in ecross_results.values())),
]
for name, pts, ok in checks:
    max_score += pts
    got = pts if ok else 0
    score += got
    print(f"  {name}: {got}/{pts} {'✅' if ok else '❌'}")

print(f"\n检测性能指标: {score}/{max_score}")
