# -*- coding: utf-8 -*-
"""3W 过渡态旁证图：正常包络基线按相位的 AUC 与平均评分。"""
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
OUT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\fig-3w-transition.png")

phases = ["过渡态故障\n(transient)", "稳态故障\n(steady)"]
auc = [0.787, 0.585]
score = [0.203, 0.077]
colors = ["#d6604d", "#2166ac"]

fig, axes = plt.subplots(1, 2, figsize=(13.5 / 2.54, 5.0 / 2.54), dpi=600)
x = np.arange(2)
ax = axes[0]
b = ax.bar(x, auc, 0.5, color=colors, alpha=0.85)
ax.bar_label(b, fmt="%.3f", padding=2, fontsize=8)
ax.axhline(0.5, ls="--", lw=0.8, color="#888")
ax.text(1.45, 0.51, "随机水平", fontsize=7, color="#888", ha="right")
ax.set_xticks(x, phases, fontsize=8)
ax.set_ylim(0, 1.0); ax.set_ylabel("AUC（vs 正常）")
ax.set_title("(a) 包络偏离检测 AUC", loc="left", fontsize=9, fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)

ax = axes[1]
b = ax.bar(x, score, 0.5, color=colors, alpha=0.85)
ax.bar_label(b, fmt="%.3f", padding=2, fontsize=8)
ax.axhline(0.0115, ls="--", lw=0.8, color="#888")
ax.text(1.45, 0.018, "正常均值", fontsize=7, color="#888", ha="right")
ax.set_xticks(x, phases, fontsize=8)
ax.set_ylim(0, 0.25); ax.set_ylabel("超包络通道比例（均值）")
ax.set_title("(b) 平均异常评分", loc="left", fontsize=9, fontweight="bold")
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print(OUT)
