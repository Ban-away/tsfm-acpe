# -*- coding: utf-8 -*-
"""图 5-9：3W 过渡态旁证图；统一论文配色、字号与中文标注。"""
import numpy as np
import matplotlib.pyplot as plt

from thesis_figure_style import MM, TEAL, SLATE, GREY, use_style, save_figure

phases = ["过渡态故障", "稳态故障"]
auc = [0.787, 0.585]
score = [0.203, 0.077]
colors = [TEAL, SLATE]

use_style(9.0)
fig, axes = plt.subplots(1, 2, figsize=(135 * MM, 50 * MM))
x = np.arange(2)

REF_BOX = dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.88)

ax = axes[0]
bars = ax.bar(x, auc, 0.50, color=colors)
ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8.2)
ax.axhline(0.5, ls="--", lw=0.8, color=GREY)
ax.set_xlim(-0.6, 1.8)
ax.text(0.5, 0.515, "随机水平", fontsize=7.8, color=GREY, ha="center")
ax.set_xticks(x, phases)
ax.set_ylim(0, 1.0)
ax.set_ylabel("AUC（相对正常）")
ax.set_title("(a) 包络偏离检测 AUC", loc="left", pad=5)
ax.grid(axis="y")
ax.set_axisbelow(True)

ax = axes[1]
bars = ax.bar(x, score, 0.50, color=colors)
ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=8.2)
ax.axhline(0.0115, ls="--", lw=0.8, color=GREY)
ax.set_xlim(-0.6, 1.8)
ax.text(0.5, 0.018, "正常均值", fontsize=7.8, color=GREY, ha="center")
ax.set_xticks(x, phases)
ax.set_ylim(0, 0.25)
ax.set_ylabel("超包络通道比例（均值）")
ax.set_title("(b) 平均异常评分", loc="left", pad=5)
ax.grid(axis="y")
ax.set_axisbelow(True)

fig.tight_layout(w_pad=2.0)
save_figure(fig, "fig-3w-transition")
