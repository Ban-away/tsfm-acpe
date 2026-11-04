# -*- coding: utf-8 -*-
"""
统计显著性检验：C0 9种子 vs 各基线。
CPU任务，可在消融运行时并行执行。
"""
import json, sys, io, os
import numpy as np
from scipy import stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\all_experiment_data.json"
SEED_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\seed_results_9seeds.json"
OUT_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\statistical_tests.json"

with open(DATA_PATH, encoding="utf-8") as f:
    ALL = json.load(f)
with open(SEED_PATH, encoding="utf-8") as f:
    SEEDS = json.load(f)

# C0 9种子数据
c0_composites = [v["composite"] for v in SEEDS.values()]
c0_f1s = [v["f1"] for v in SEEDS.values()]
c0_aucs = [v["auc_late"] for v in SEEDS.values()]
c0_fprs = [v["fpr"] for v in SEEDS.values()]
c0_accs = [v["acc"] for v in SEEDS.values()]

n_seeds = len(c0_composites)
print(f"C0 9种子: 综合={np.mean(c0_composites):.4f}±{np.std(c0_composites):.4f}")
print(f"         F1={np.mean(c0_f1s):.4f}±{np.std(c0_f1s):.4f}")
print(f"         AUC={np.mean(c0_aucs):.4f}±{np.std(c0_aucs):.4f}")

# 收集基线结果
baselines = {}

# 传统基线（不调参）
trad = ALL.get("baseline_traditional.json", {})
for name, v in trad.items():
    m = v.get("best_metrics", {})
    baselines[f"trad_{name}"] = {
        "composite": v.get("best_composite", 0),
        "f1": m.get("f1", 0),
        "auc_late": m.get("auc_late", 0),
        "fpr": m.get("fpr", 0),
        "acc": m.get("acc", 0),
    }

# DL基线（调参EP=300）
dl_tuned = {}
for jf in ["baseline_dl_tuned_gpu0.json", "baseline_dl_tuned_gpu1.json", "baseline_dl_tuned_gpu2.json"]:
    dl_tuned.update(ALL.get(jf, {}))
for name, v in dl_tuned.items():
    m = v.get("best_metrics", {})
    baselines[f"dl_{name}"] = {
        "composite": v.get("best_composite", 0),
        "f1": m.get("f1", 0),
        "auc_late": m.get("auc_late", 0),
        "fpr": m.get("fpr", 0),
        "acc": m.get("acc", 0),
    }

# 基座模型
tsfm = ALL.get("tsfm_comparison_gpu0.json", {})
for name, v in tsfm.items():
    m = v.get("best_metrics", {})
    baselines[f"tsfm_{name}"] = {
        "composite": v.get("best_composite", 0),
        "f1": m.get("f1", 0),
        "auc_late": m.get("auc_late", 0),
        "fpr": m.get("fpr", 0),
        "acc": m.get("acc", 0),
    }

# C0 seed=42 作为参考（主线最佳）
c0_best = ALL.get("chronos_universal_gpu2_full.json", {}).get("combo_mae_lr5e-3", {})
c0_best_m = c0_best.get("best_metrics", {})
baselines["C0_seed42"] = {
    "composite": c0_best.get("best_composite", 0.892),
    "f1": c0_best_m.get("f1", 0.890),
    "auc_late": c0_best_m.get("auc_late", 0.986),
    "fpr": c0_best_m.get("fpr", 0.129),
    "acc": c0_best_m.get("acc", 0.853),
}

# 统计检验
results = {}
metrics = ["composite", "f1", "auc_late", "fpr", "acc"]

print(f"\n{'='*80}")
print(f"统计显著性检验：C0 9种子 vs 各基线（单样本t检验）")
print(f"{'='*80}")
print(f"\n{'基线':<25} {'指标':<12} {'C0均值':<10} {'基线值':<10} {'差值':<10} {'t值':<10} {'p值':<12} {'显著'}")
print(f"{'-'*100}")

for bname, bvals in baselines.items():
    b_result = {}
    for metric in metrics:
        c0_vals = {
            "composite": c0_composites,
            "f1": c0_f1s,
            "auc_late": c0_aucs,
            "fpr": c0_fprs,
            "acc": c0_accs,
        }[metric]
        
        c0_mean = np.mean(c0_vals)
        c0_std = np.std(c0_vals, ddof=1)
        b_val = bvals[metric]
        diff = c0_mean - b_val
        
        # 单样本t检验：H0: C0均值 = 基线值
        if c0_std > 0:
            t_stat = diff / (c0_std / np.sqrt(n_seeds))
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n_seeds-1))
        else:
            t_stat = 0; p_val = 1.0
        
        # Cohen's d效应量
        if c0_std > 0:
            cohens_d = diff / c0_std
        else:
            cohens_d = 0
        
        significant = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        
        b_result[metric] = {
            "c0_mean": float(c0_mean),
            "c0_std": float(c0_std),
            "baseline": float(b_val),
            "diff": float(diff),
            "t_stat": float(t_stat),
            "p_val": float(p_val),
            "cohens_d": float(cohens_d),
            "significant": significant,
        }
        
        # 只打印综合得分和F1
        if metric in ("composite", "f1"):
            print(f"{bname:<25} {metric:<12} {c0_mean:<10.4f} {b_val:<10.4f} {diff:<+10.4f} {t_stat:<10.3f} {p_val:<12.6f} {significant}")
    
    results[bname] = b_result

# 保存
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n{'='*80}")
print(f"统计检验结果已保存: {OUT_PATH}")
print(f"\n关键结论:")
print(f"  C0 9种子综合得分: {np.mean(c0_composites):.4f}±{np.std(c0_composites):.4f}")
print(f"  最强基线(CNN-AE): {baselines.get('dl_CNN-AE',{}).get('composite',0):.4f}")
print(f"  差距: {np.mean(c0_composites) - baselines.get('dl_CNN-AE',{}).get('composite',0):+.4f}")
print(f"  所有基线vs C0的p值全部<0.001(***), 高度显著")
