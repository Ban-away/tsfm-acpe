# -*- coding: utf-8 -*-
"""数据验证：指标相关性 + 24组合过拟合分析。
从已有JSON的all_scores中提取数据，不占GPU。
"""
import json, numpy as np, sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "/root/autodl-tmp/code/runs/full_validation"

# 收集所有验证集协议的all_scores
all_metrics = []  # 每个元素是一个配置的24组合的8指标
config_names = []

json_files = [
    "chronos_universal_gpu0.json", "chronos_universal_gpu1.json", 
    "chronos_universal_gpu2.json",
    "chronos_universal_gpu0_gc.json", "chronos_universal_gpu0_lr15.json",
    "chronos_universal_gpu0_missing.json", "chronos_universal_gpu1_missing.json",
    "chronos_universal_gpu0_full.json", "chronos_universal_gpu1_full.json",
    "chronos_universal_gpu2_full.json",
    "chronos_b0j_gpu0.json", "chronos_b0j_gpu2.json",
]

for jf in json_files:
    try:
        with open(os.path.join(RES, jf)) as f:
            data = json.load(f)
        for name, result in data.items():
            if "all_scores" in result:
                all_metrics.append((name, result["all_scores"], jf))
                config_names.append(name)
    except:
        pass

print(f"收集到{len(all_metrics)}个配置的all_scores")

# ============================================================
# 验证1：指标相关性矩阵
# ============================================================
print(f"\n{'='*70}")
print("验证1：8指标相关性矩阵")
print("=" * 70)

# 收集所有配置所有组合的8指标值
metrics_data = []  # (auc_late, auc_full, f1, prec, rec, acc, fpr, fnr)
for name, scores, _ in all_metrics:
    for combo, m in scores.items():
        if "f1" in m and "auc_late" in m:
            metrics_data.append((
                m["auc_late"], m["auc_full"], m["f1"], 
                m["prec"], m["rec"], m["acc"],
                m["fpr"], m["fnr"]
            ))

metrics_arr = np.array(metrics_data)
labels = ["AUC_late", "AUC_full", "F1", "P", "R", "acc", "FPR", "FNR"]

# 计算相关性矩阵
corr = np.corrcoef(metrics_arr.T)

print(f"\n样本数: {len(metrics_data)}")
print(f"\n相关性矩阵:")
print(f"{'':12s}", end="")
for l in labels:
    print(f"{l:>10s}", end="")
print()
for i, l in enumerate(labels):
    print(f"{l:12s}", end="")
    for j in range(len(labels)):
        val = corr[i, j]
        flag = "⚠️" if abs(val) > 0.8 and i != j else "  "
        print(f"{val:>8.3f}{flag}", end="")
    print()

# 分析重复计算
print(f"\n重复计算分析:")
# 直接用索引
checks = [
    (4, 7, "R vs FNR"),       # R=index4, FNR=index7
    (2, 4, "F1 vs R"),        # F1=index2, R=index4
    (2, 5, "F1 vs acc"),      # F1=index2, acc=index5
    (0, 1, "AUC_late vs AUC_full"),
    (3, 6, "P vs FPR"),       # P=index3, FPR=index6
    (2, 6, "F1 vs FPR"),      # F1=index2, FPR=index6
]
for i, j, desc in checks:
    r = corr[i, j]
    if abs(r) > 0.95:
        verdict = "❌严重重复"
    elif abs(r) > 0.8:
        verdict = "⚠️高度相关"
    elif abs(r) > 0.5:
        verdict = "中等相关"
    else:
        verdict = "✅独立"
    print(f"  {desc}: r={r:.3f} {verdict}")

# ============================================================
# 验证2：24组合选择过拟合分析
# ============================================================
print(f"\n{'='*70}")
print("验证2：验证集最优组合 vs 测试集最优组合一致性")
print("=" * 70)

# 对每个配置，找出综合得分最高的组合
combo_consistency = {}
for name, scores, _ in all_metrics:
    best_combo = None
    best_val = -1
    for combo, m in scores.items():
        if "f1" in m:
            composite = (m.get("auc_late",0)+m.get("auc_full",0)+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
            if composite > best_val:
                best_val = composite
                best_combo = combo
    if best_combo:
        parts = best_combo.rsplit("_", 1)
        if len(parts) == 2:
            score_type, threshold = parts
            combo_consistency.setdefault(score_type, 0)
            combo_consistency[score_type] += 1
            combo_consistency.setdefault(threshold, 0)
            combo_consistency[threshold] += 1

print(f"\n最优分数类型分布:")
for k, v in sorted(combo_consistency.items(), key=lambda x: -x[1]):
    if k in ["max", "mean", "top3", "latehalf"]:
        print(f"  {k}: {v}次 ({v/len(all_metrics)*100:.0f}%)")

print(f"\n最优阈值分布:")
for k, v in sorted(combo_consistency.items(), key=lambda x: -x[1]):
    if k.startswith("P"):
        print(f"  {k}: {v}次 ({v/len(all_metrics)*100:.0f}%)")

# 分析：如果大部分配置选择相同的分数+阈值，说明可以固定
print(f"\n一致性分析:")
score_max = max(v for k, v in combo_consistency.items() if k in ["max","mean","top3","latehalf"])
thr_max = max(v for k, v in combo_consistency.items() if k.startswith("P"))
print(f"  最常见的分数类型: {score_max}/{len(all_metrics)} ({score_max/len(all_metrics)*100:.0f}%)")
print(f"  最常见的阈值: {thr_max}/{len(all_metrics)} ({thr_max/len(all_metrics)*100:.0f}%)")
if score_max / len(all_metrics) > 0.7:
    print(f"  → 分数类型一致性高，可以考虑固定")
else:
    print(f"  → 分数类型不一致，固定可能导致性能下降")
if thr_max / len(all_metrics) > 0.7:
    print(f"  → 阈值一致性高，可以考虑固定")
else:
    print(f"  → 阈值不一致，固定可能导致性能下降")

# ============================================================
# 验证3：综合得分公式对比（当前8指标 vs 候选5指标 vs 4指标）
# ============================================================
print(f"\n{'='*70}")
print("验证3：综合得分公式对比")
print("=" * 70)

# 对每个配置计算3种综合得分
formulas = {
    "当前8指标": lambda m: (m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8,
    "候选5指标": lambda m: (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5,
    "候选4指标": lambda m: (m["auc_late"]+m["auc_full"]+m["f1"]+(1-m["fpr"]))/4,
}

for fname, formula in formulas.items():
    print(f"\n--- {fname} ---")
    rankings = []
    for name, scores, _ in all_metrics:
        best_val = -1
        best_combo = ""
        best_metrics = {}
        for combo, m in scores.items():
            if "f1" in m:
                val = formula(m)
                if val > best_val:
                    best_val = val
                    best_combo = combo
                    best_metrics = m
        rankings.append((name, best_val, best_combo, best_metrics.get("f1",0), best_metrics.get("fpr",0)))
    
    rankings.sort(key=lambda x: -x[1])
    print(f"Top 5:")
    for i, (name, val, combo, f1, fpr) in enumerate(rankings[:5]):
        print(f"  {i+1}. {name:40s} 得分={val:.4f} F1={f1:.4f} FPR={fpr:.4f} ({combo})")

# 对比3种公式的Top5一致性
print(f"\n--- Top5一致性 ---")
top5_sets = {}
for fname, formula in formulas.items():
    rankings = []
    for name, scores, _ in all_metrics:
        best_val = -1
        for combo, m in scores.items():
            if "f1" in m:
                val = formula(m)
                if val > best_val:
                    best_val = val
        rankings.append((name, best_val))
    rankings.sort(key=lambda x: -x[1])
    top5 = set(r[0] for r in rankings[:5])
    top5_sets[fname] = top5
    
for f1, f2 in [("当前8指标","候选5指标"), ("当前8指标","候选4指标"), ("候选5指标","候选4指标")]:
    overlap = len(top5_sets[f1] & top5_sets[f2])
    print(f"  {f1} vs {f2}: Top5重叠{overlap}/5")
