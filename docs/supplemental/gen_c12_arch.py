# -*- coding: utf-8 -*-
"""C12 架构对照图：self/next/next_ps/D臂 的 AUC(late) 与 FPR（n=5）。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\fig-c12-arch.png")

labels = ["self\n(重构)", "next\n(预测)", "next_ps\n(逐时刻预测)", "D臂\n(重构+FiLM)"]
auc = [0.9812, 0.9818, 0.9878, 0.9831]
auc_sd = [0.0033, 0.0036, 0.0002, 0.0032]
fpr = [0.0759, 0.0808, 0.2281, 0.0998]
fpr_sd = [0.0129, 0.0105, 0.0283, 0.0246]
colors = ["#2166ac", "#1b9e77", "#d6604d", "#7570b3"]

fig, axes = plt.subplots(1, 2, figsize=(13.5 / 2.54, 5.2 / 2.54), dpi=600)
x = np.arange(4)
ax = axes[0]
b = ax.bar(x, auc, 0.6, yerr=auc_sd, capsize=3, color=colors, alpha=0.85, error_kw={"lw": 0.8})
ax.bar_label(b, fmt="%.3f", padding=2, fontsize=7)
ax.set_xticks(x, labels, fontsize=7.5)
ax.set_ylim(0.95, 1.0)
ax.set_ylabel("AUC(late)")
ax.set_title("(a) 晚段排序能力", loc="left", fontsize=9, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

ax = axes[1]
b = ax.bar(x, fpr, 0.6, yerr=fpr_sd, capsize=3, color=colors, alpha=0.85, error_kw={"lw": 0.8})
ax.bar_label(b, fmt="%.3f", padding=2, fontsize=7)
ax.set_xticks(x, labels, fontsize=7.5)
ax.set_ylim(0, 0.30)
ax.set_ylabel("正常误报率 FPR")
ax.set_title("(b) 正常误报率", loc="left", fontsize=9, fontweight="bold")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print(OUT)
