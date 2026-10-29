# -*- coding: utf-8 -*-
"""统计检验完善：Wilcoxon符号秩检验 + Cohen's d 效应量 + 95% CI。

读取全部实验结果（5种子 + 基线），计算完整统计检验。
"""
import json, os, sys, io, numpy as np
from scipy import stats as scipy_stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RESULTS_DIR = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\方案设计\V5\实验记录"
TEST_UNITS = [11, 14, 15, 20]

def load_json(name):
    path = os.path.join(RESULTS_DIR, name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

print("=== 统计检验完善 ===\n")

# 1. 加载 A 组种子结果
a_seeds = {}
for s in [42, 123, 2024, 2026, 7]:
    fname = f"full_A_final_s{s}.json"
    d = load_json(fname)
    if d and "results" in d and "per_unit" in d["results"]:
        a_seeds[s] = d["results"]["per_unit"]
        print(f"  ✅ A_seed_{s}")
    else:
        print(f"  ❌ A_seed_{s} (未找到)")

# 2. 加载基线
baselines = {}
for name, fname in [("CNN-AE", "full_G_cnn_ae.json"), ("iTrans-VAE", "full_H_itrans_vae.json"),
                     ("iTrans-VAE+FiLM", "full_J_itrans_vae_film.json"), ("MLP-AE", "full_L_mlp_ae.json"),
                     ("确定性", "full_I_chronos_deterministic.json")]:
    d = load_json(fname)
    if d and "results" in d and "per_unit" in d["results"]:
        baselines[name] = d["results"]["per_unit"]
        print(f"  ✅ 基线: {name}")

print(f"\nA组种子数: {len(a_seeds)}, 基线数: {len(baselines)}")

# 3. A 组多种子统计
if len(a_seeds) >= 2:
    print(f"\n=== A组 {len(a_seeds)} 种子统计 ===")
    for metric in ["late_max", "full_max", "late_recon", "full_recon"]:
        vals_per_unit = {}
        for u in TEST_UNITS:
            u_str = str(u)
            vals = []
            for s, pu in a_seeds.items():
                if u_str in pu and metric in pu[u_str]:
                    v = pu[u_str][metric]
                    if v is not None and not np.isnan(v):
                        vals.append(v)
            vals_per_unit[u] = vals
        
        all_vals = [np.mean(vals_per_unit[u]) for u in TEST_UNITS if len(vals_per_unit[u]) > 0]
        
        mean = np.mean(all_vals)
        std = np.std(all_vals, ddof=1) if len(all_vals) > 1 else 0
        ci95 = 1.96 * std / np.sqrt(len(all_vals)) if len(all_vals) > 1 else 0
        
        print(f"  {metric}: {mean:.4f} ± {std:.4f} (CI95: ±{ci95:.4f})")
        for u in TEST_UNITS:
            vals = vals_per_unit[u]
            if vals:
                print(f"    u{u}: {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f} (n={len(vals)})")

# 4. 配对 t 检验 + Wilcoxon + Cohen's d
print(f"\n=== 配对统计检验 (n=4机组) ===")
print(f"{'对比':<25} {'t(paired)':<12} {'p(t)':<10} {'Wilcoxon':<12} {'p(W)':<10} {'Cohen_d':<10}")
print("-" * 79)

if len(a_seeds) >= 1:
    # A组均值（逐机组）
    a_means = {}
    for u in TEST_UNITS:
        u_str = str(u)
        vals = [a_seeds[s][u_str]["late_max"] for s in a_seeds if u_str in a_seeds[s]]
        a_means[u] = np.mean(vals)
    
    a_vals = [a_means[u] for u in TEST_UNITS]
    
    for bname, bdata in baselines.items():
        b_vals = [bdata[str(u)]["late_max"] for u in TEST_UNITS]
        
        # 配对 t 检验
        t_stat, t_p = scipy_stats.ttest_rel(a_vals, b_vals)
        
        # Wilcoxon 符号秩检验
        try:
            w_stat, w_p = scipy_stats.wilcoxon(a_vals, b_vals)
        except:
            w_stat, w_p = float("nan"), float("nan")
        
        # Cohen's d 效应量
        diff = np.array(a_vals) - np.array(b_vals)
        d_effect = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else float("inf")
        
        sig = "***" if t_p < 0.01 else "**" if t_p < 0.05 else "*" if t_p < 0.1 else "ns"
        print(f"  vs {bname:<22} {t_stat:<12.3f} {t_p:<10.4f} {w_stat:<12.3f} {w_p:<10.4f} {d_effect:<10.3f} {sig}")

# 5. full_max 同样检验
print(f"\n=== full_max 配对检验 ===")
print(f"{'对比':<25} {'t(paired)':<12} {'p(t)':<10} {'Cohen_d':<10}")
print("-" * 57)

if len(a_seeds) >= 1:
    a_means_f = {}
    for u in TEST_UNITS:
        u_str = str(u)
        vals = [a_seeds[s][u_str]["full_max"] for s in a_seeds if u_str in a_seeds[s]]
        a_means_f[u] = np.mean(vals)
    
    a_vals_f = [a_means_f[u] for u in TEST_UNITS]
    
    for bname, bdata in baselines.items():
        b_vals_f = [bdata[str(u)]["full_max"] for u in TEST_UNITS]
        t_stat, t_p = scipy_stats.ttest_rel(a_vals_f, b_vals_f)
        diff = np.array(a_vals_f) - np.array(b_vals_f)
        d_effect = np.mean(diff) / np.std(diff, ddof=1) if np.std(diff, ddof=1) > 0 else float("inf")
        sig = "***" if t_p < 0.01 else "**" if t_p < 0.05 else "*" if t_p < 0.1 else "ns"
        print(f"  vs {bname:<22} {t_stat:<12.3f} {t_p:<10.4f} {d_effect:<10.3f} {sig}")

# 6. 效应量解读
print(f"\n=== 效应量解读 ===")
print("Cohen's d: 0.2=小, 0.5=中, 0.8=大, >1.0=极大")

# 7. 保存
results = {
    "n_seeds": len(a_seeds),
    "n_baselines": len(baselines),
    "note": "配对t检验+Wilcoxon+Cohen_d, n=4机组"
}
with open(os.path.join(RESULTS_DIR, "statistical_tests_full.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\n保存: statistical_tests_full.json")
print("DONE")
