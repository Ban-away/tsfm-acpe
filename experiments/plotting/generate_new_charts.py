# -*- coding: utf-8 -*-
"""
生成新增图表 + 更新文档 + 同步Gitee
1. 5种子消融对比图（带误差棒）
2. A+C改进方案对比图
3. 时序注意力vs mean对比图
4. 各传感器AUC图
"""
import json, os, sys, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"

C = {"chronos":"#1565C0","moirai":"#EF6C00","moment":"#C62828","dl":"#2E7D32",
     "trad":"#757575","highlight":"#AD1457","cross":"#00838F","p0":"#6A1B9A"}

DATA_DIR = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据"
FIG_DIR = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
V5FIG = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\方案设计\V5\图表"

# 加载5种子数据
with open(os.path.join(DATA_DIR, "ablation_multiseed_5seeds.json"), encoding="utf-8") as f:
    ms = json.load(f)

seeds = [42, 123, 456, 789, 999]
configs = ["full", "noVAE", "noRecon"]
data = {}
for cfg in configs:
    comps = []; f1s = []; fprs = []
    for s in seeds:
        key = f"{cfg}_seed{s}"
        if key in ms:
            v = ms[key]
            comps.append(v["best_composite_5"])
            f1s.append(v["best_metrics_5"]["f1"])
            fprs.append(v["best_metrics_5"]["fpr"])
    data[cfg] = {"comp": comps, "f1": f1s, "fpr": fprs}

def save(fig, cat, name):
    for d in [FIG_DIR, os.path.join(V5FIG, cat)]:
        os.makedirs(d, exist_ok=True) if d == FIG_DIR else None
        os.makedirs(os.path.join(V5FIG, cat), exist_ok=True)
        fig.savefig(os.path.join(d if d == FIG_DIR else os.path.join(V5FIG, cat), name))
    plt.close(fig)
    print(f"  [OK] {cat}/{name}")

# ============================================================
# 图45: 5种子消融对比（带误差棒）
# ============================================================
print("生成图45: 5种子消融对比")
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, metric, label in zip(axes, ["comp", "f1", "fpr"], ["综合得分", "F1", "FPR"]):
    x = np.arange(len(configs))
    means = [np.mean(data[c][metric]) for c in configs]
    stds = [np.std(data[c][metric], ddof=1) for c in configs]
    colors = [C["chronos"], C["moirai"], C["cross"]]
    bars = ax.bar(x, means, yerr=stds, capsize=8, color=colors, edgecolor="black", alpha=0.8)
    # 散点
    for i, c in enumerate(configs):
        ax.scatter([i]*len(data[c][metric]), data[c][metric], color="black", zorder=5, s=20)
    ax.set_xticks(x); ax.set_xticklabels(configs, fontsize=11)
    ax.set_ylabel(label, fontsize=12)
    ax.set_title(f"{label} (5种子)", fontsize=13)
    # 标注均值
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+s+0.003, f"{m:.3f}", ha="center", fontsize=10)
plt.suptitle("消融实验5种子验证（带误差棒和散点）", fontsize=15, y=1.02)
save(fig, "04_消融实验", "fig45_ablation_5seed_errorbar.png")

# ============================================================
# 图46: A+C改进方案对比
# ============================================================
print("生成图46: A+C改进对比")
# 从GPU0日志提取结果（硬编码，因为npz部分损坏）
strategies = ["基准\nmax_P99", "A1\n逆误差加权", "A2\ntop-k", "A3\n方差归一化", "C1\n工况自适应", "C2\nA3+C1"]
vae_scores = [0.9008, 0.8528, 0.8889, 0.8092, 0.8984, 0.8294]
novae_scores = [0.8908, 0.8263, None, 0.7704, 0.8913, 0.7981]  # A2没跑noVAE

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(strategies))
width = 0.35
bars1 = ax.bar(x-width/2, vae_scores, width, label="VAE(full)", color=C["chronos"], edgecolor="black")
novae_valid = [s if s is not None else 0 for s in novae_scores]
bars2 = ax.bar(x+width/2, novae_valid, width, label="noVAE", color=C["moirai"], edgecolor="black", alpha=0.7)
ax.axhline(y=0.9008, color=C["chronos"], linestyle=":", alpha=0.5, label="VAE基准")
ax.axhline(y=0.8908, color=C["moirai"], linestyle=":", alpha=0.5, label="noVAE基准")
ax.set_xticks(x); ax.set_xticklabels(strategies, fontsize=10)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("A+C改进方案对比（VAE vs noVAE）", fontsize=15, pad=12)
ax.legend(fontsize=10); ax.set_ylim(0.7, 0.95)
for bar, s in zip(bars1, vae_scores):
    ax.text(bar.get_x()+bar.get_width()/2, s+0.003, f"{s:.3f}", ha="center", fontsize=8)
save(fig, "04_消融实验", "fig46_ac_improvement_comparison.png")

# ============================================================
# 图47: 时序注意力 vs mean pooling
# ============================================================
print("生成图47: 注意力vs mean")
metrics_attn = {"综合": 0.877, "F1": 0.816, "FPR": 0.078, "AUC_l": 0.981, "AUC_f": 0.891}
metrics_mean = {"综合": 0.901, "F1": 0.890, "FPR": 0.129, "AUC_l": 0.986, "AUC_f": 0.904}

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(metrics_mean))
width = 0.35
vals_mean = list(metrics_mean.values())
vals_attn = list(metrics_attn.values())
bars1 = ax.bar(x-width/2, vals_mean, width, label="mean pooling(基准)", color=C["chronos"], edgecolor="black")
bars2 = ax.bar(x+width/2, vals_attn, width, label="temporal attention", color=C["highlight"], edgecolor="black")
ax.set_xticks(x); ax.set_xticklabels(list(metrics_mean.keys()), fontsize=11)
ax.set_ylabel("值", fontsize=13)
ax.set_title("时序注意力 vs Mean Pooling", fontsize=15, pad=12)
ax.legend(fontsize=11); ax.set_ylim(0, 1.1)
for bars, vals in [(bars1, vals_mean), (bars2, vals_attn)]:
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
save(fig, "04_消融实验", "fig47_attention_vs_mean.png")

# ============================================================
# 图48: 各传感器AUC（从VAE npz加载）
# ============================================================
print("生成图48: 各传感器AUC")
from sklearn.metrics import roc_auc_score
try:
    sq = np.load(os.path.join(DATA_DIR, "sq_analysis_data.npz"), allow_pickle=True)
    test_sq = sq['test_sq_sensor']  # (n_test, 14)
    test_yl = sq['test_yl']
    test_y = sq['test_y']
    sensor_names = sq['sensor_names']
    
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(14)
    aucs_late = [roc_auc_score(test_yl, test_sq[:, s]) for s in range(14)]
    aucs_full = [roc_auc_score(test_y, test_sq[:, s]) for s in range(14)]
    bars1 = ax.bar(x-0.15, aucs_late, 0.3, label="AUC(late)", color=C["chronos"], edgecolor="black")
    bars2 = ax.bar(x+0.15, aucs_full, 0.3, label="AUC(full)", color=C["highlight"], edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels([str(sensor_names[s]) for s in range(14)], fontsize=9, rotation=30)
    ax.set_ylabel("AUC", fontsize=13)
    ax.set_title("各传感器单独AUC（重构误差区分力）", fontsize=15, pad=12)
    ax.legend(fontsize=11); ax.set_ylim(0.4, 1.05)
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="随机")
    save(fig, "01_数据概览", "fig48_sensor_auc.png")
except Exception as e:
    print(f"  跳过传感器AUC图: {e}")

# ============================================================
# 图49: 5种子逐种子对比（折线图）
# ============================================================
print("生成图49: 5种子逐种子对比")
fig, ax = plt.subplots(figsize=(10, 5))
for cfg, color in zip(configs, [C["chronos"], C["moirai"], C["cross"]]):
    vals = data[cfg]["comp"]
    ax.plot(seeds[:len(vals)], vals, "o-", linewidth=2, markersize=8, label=cfg, color=color)
    ax.fill_between(seeds[:len(vals)], 
                    [v-np.std(data[cfg]["comp"]) for v in vals],
                    [v+np.std(data[cfg]["comp"]) for v in vals], alpha=0.1, color=color)
ax.set_xlabel("随机种子", fontsize=13)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("消融实验5种子逐种子对比", fontsize=15, pad=12)
ax.legend(fontsize=11)
for cfg in configs:
    m = np.mean(data[cfg]["comp"])
    s = np.std(data[cfg]["comp"])
    ax.axhline(y=m, color={"full":C["chronos"],"noVAE":C["moirai"],"noRecon":C["cross"]}[cfg], linestyle="--", alpha=0.3)
save(fig, "04_消融实验", "fig49_ablation_5seed_lineplot.png")

print(f"\n新增5张图表完成")
