# -*- coding: utf-8 -*-
"""图 5-1：训练轮数与预热；保留论文表格数值，统一配色和字体。"""
import matplotlib.pyplot as plt
from thesis_figure_style import TEAL, OCHRE, SLATE, use_style, save_figure

use_style(9.0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), dpi=300)
ep, ep_score = [300, 400, 500], [0.901, 0.898, 0.833]
ax1.plot(ep, ep_score, "o-", color=TEAL, markersize=5, linewidth=1.2)
for e, s in zip(ep, ep_score):
    ax1.annotate(f"{s:.3f}", (e, s), textcoords="offset points", xytext=(0, 7),
                 ha="center", fontsize=8)
ax1.set(xlabel="训练轮数", ylabel="综合得分", ylim=(0.80, 0.93), xticks=ep)
ax1.grid(axis="y")
ax1.set_axisbelow(True)
ax1.set_title("(a) 训练轮数的作用", fontsize=9)

warm, warm_score = [10, 50], [0.834, 0.846]
ax2.plot(warm, warm_score, "s-", color=OCHRE, markersize=5, linewidth=1.2)
for w, s in zip(warm, warm_score):
    ax2.annotate(f"{s:.3f}", (w, s), textcoords="offset points", xytext=(0, 7),
                 ha="center", fontsize=8)
ax2.axhline(0.901, color=SLATE, linestyle="--", linewidth=0.8)
ax2.text(12, 0.905, "无预热 0.901", fontsize=8, color=SLATE)
ax2.set(xlabel="预热轮数", ylabel="综合得分", ylim=(0.80, 0.93), xticks=warm)
ax2.grid(axis="y")
ax2.set_axisbelow(True)
ax2.set_title("(b) 学习率预热的作用", fontsize=9)
fig.tight_layout()
save_figure(fig, "fig-training")
