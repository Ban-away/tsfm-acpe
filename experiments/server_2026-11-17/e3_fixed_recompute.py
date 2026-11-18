# -*- coding: utf-8 -*-
"""E3固定规则重算：max池化+P99（先验规则）vs 24组合最优（现0.905的来源）
统一公式: (F1 + PR-AUC + AUC_late + Precision + (1-FPR)) / 5
- PR-AUC: 来自e3_unified_scores.json（max池化，npz重算）
- 其余: 来自各E3 JSON的all_score_results['max_P99']
"""
import json, glob, numpy as np
from scipy import stats

E3_DIR = glob.glob("/root/autodl-tmp/logs_results/E3_*/")[0]
OUT = "/root/autodl-tmp/logs_results/e3_fixed_rule_scores.json"

# PR-AUC per arm/seed (max池化)
uni = json.load(open("/root/autodl-tmp/logs_results/e3_unified_scores.json"))

results = {}
print("=== E3固定规则(max池化+P99) vs 24组合最优 ===\n")
for arm in ["A_none", "B_corrected", "C_binmean", "D_film"]:
    fixed_scores, best_scores = [], []
    for seed in [42, 123, 456]:
        jp = f"{E3_DIR}e3_{arm}_seed{seed}.json"
        r = json.load(open(jp))
        # 固定规则: max池化 + P99
        m = r["all_scores"]["max_P99"]
        pr = uni[f"{arm}_s{seed}"]["pr_auc"]
        fixed = (m["f1"] + pr + m["auc_late"] + m["prec"] + (1 - m["fpr"])) / 5
        # 24组合最优(best_metrics, 与现0.905同源)
        bm = r["best_metrics"]
        best = uni[f"{arm}_s{seed}"]["unified_score_late"]
        fixed_scores.append(fixed); best_scores.append(best)
        print(f"  {arm:12s} s{seed}: fixed={fixed:.4f} (F1={m['f1']:.3f} FPR={m['fpr']:.3f} P={m['prec']:.3f}) | best24={best:.4f} ({r['best_score']}) | Δ={best-fixed:+.4f}")
    results[arm] = {
        "fixed_mean": round(float(np.mean(fixed_scores)), 4),
        "fixed_std": round(float(np.std(fixed_scores)), 4),
        "fixed_per_seed": [round(float(x), 4) for x in fixed_scores],
        "best24_mean": round(float(np.mean(best_scores)), 4),
        "selection_gain": round(float(np.mean(best_scores) - np.mean(fixed_scores)), 4),
        "fixed_rule": "max pooling + P99 (validation percentile)",
    }
    print(f"  {arm:12s} 固定: {np.mean(fixed_scores):.4f}±{np.std(fixed_scores):.4f} | 最优: {np.mean(best_scores):.4f} | 选择增益: {np.mean(best_scores)-np.mean(fixed_scores):+.4f}\n")

# 固定规则下的配对检验
d_fixed = results["D_film"]["fixed_per_seed"]
a_fixed = results["A_none"]["fixed_per_seed"]
t_f, p_f = stats.ttest_rel(d_fixed, a_fixed)
d_best = [uni[f"D_film_s{s}"]["unified_score_late"] for s in [42, 123, 456]]
a_best = [uni[f"A_none_s{s}"]["unified_score_late"] for s in [42, 123, 456]]
t_b, p_b = stats.ttest_rel(d_best, a_best)
results["stats"] = {
    "FiLM_D_vs_A_fixed": {"t": round(float(t_f), 3), "p": round(float(p_f), 4), "significant": bool(p_f < 0.05)},
    "FiLM_D_vs_A_best24": {"t": round(float(t_b), 3), "p": round(float(p_b), 4), "significant": bool(p_b < 0.05)},
    "mainline_vs_cnnAe_0866_fixed": {
        "t": None, "note": "单样本t检验待CNN-AE fair结果落地后补充"
    },
}
print(f"FiLM效应(固定规则): t={t_f:.3f} p={p_f:.4f} {'显著' if p_f < 0.05 else '不显著'}")
print(f"FiLM效应(24最优):   t={t_b:.3f} p={p_b:.4f} {'显著' if p_b < 0.05 else '不显著'}")

# 主线固定值 vs CNN-AE
main_fixed = results["D_film"]["fixed_mean"]
t_m, p_m = stats.ttest_1samp(d_fixed, 0.866)
results["stats"]["mainline_vs_cnnAe_0866_fixed"] = {
    "t": round(float(t_m), 3), "p": round(float(p_m), 4),
    "significant": bool(p_m < 0.05),
    "note": "CNN-AE旧值0.866(5000窗EP100)对照；CNN-AE fair对照待A1落地"
}
print(f"主线固定{main_fixed:.4f} vs CNN-AE旧0.866: t={t_m:.3f} p={p_m:.4f}")

with open(OUT, "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nSaved: {OUT}")
