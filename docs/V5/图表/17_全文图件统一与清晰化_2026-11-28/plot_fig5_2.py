# -*- coding: utf-8 -*-
"""p09 论文版：阈值百分位 × 聚合方式联合敏感性的 2×2 面板。
去掉原图顶部的 "(f)" 标题与底部四行注脚（要点移入 LaTeX caption），
保留四面板、图例与最优点标记。数据源 ablation_gpu0.full.all_scores。"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\03_实验数据\all_experiment_data.json"
OUT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\style_unified_2026-11-28\output\fig-threshold-joint.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

with open(P, encoding="utf-8") as f:
    d = json.load(f)
all_scores = d["ablation_gpu0.json"]["full"]["all_scores"]

PCTS = [85, 90, 93, 95, 97, 99]
AGGS = [("max", "取窗口内最大值", "#1f4b52", "o", 1.9, "-"),
        ("top3", "取前三个最大值均值", "#a8763e", "s", 1.5, "--"),
        ("latehalf", "取后半段均值", "#5b7a8c", "^", 1.5, "-."),
        ("mean", "取窗口内均值", "#9aa0a6", "D", 1.4, ":")]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.linewidth"] = 0.7
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

PANELS = [("composite_5", "综合得分 $\\uparrow$"),
          ("f1", "$F_1$ $\\uparrow$"),
          ("fpr", "误报率 FPR $\\downarrow$"),
          ("acc", "准确率 $\\uparrow$")]

fig, axes = plt.subplots(2, 2, figsize=(7.05, 4.15), dpi=320)
fig.patch.set_facecolor("white")
axes = axes.ravel()

for ax, (key, title) in zip(axes, PANELS):
    for agg, label, color, mk, lw, ls in AGGS:
        ys = [all_scores["%s_P%d" % (agg, p)][key] for p in PCTS]
        ax.plot(PCTS, ys, ls, color=color, lw=lw, marker=mk,
                markersize=4.6, markerfacecolor="white", markeredgewidth=1.0,
                label=label, zorder=3)
        # 该线在本指标下的最优点
        idx = int(np.argmin(ys)) if key == "fpr" else int(np.argmax(ys))
        ax.plot(PCTS[idx], ys[idx], "o", color=color, markersize=7.4,
                markerfacecolor="white", markeredgewidth=1.5, zorder=4,
                clip_on=True)
    ax.set_xticks(PCTS)
    ax.set_xticklabels(["P%d" % p for p in PCTS], fontsize=8.3)
    ax.tick_params(axis="y", labelsize=8.1, length=2.6, width=0.6)
    ax.set_xlabel("健康验证集阈值百分位", fontsize=9.0, labelpad=3)
    ax.text(0.0, 1.015, title, transform=ax.transAxes,
            fontsize=9.5, ha="left", va="bottom")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.spines["left"].set_linewidth(0.7)

handles = [Line2D([0], [0], color=c, lw=lw, ls=ls, marker=mk, markersize=4.6,
                  markerfacecolor="white", markeredgewidth=1.0, label=lab)
           for agg, lab, c, mk, lw, ls in AGGS]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
           fontsize=8.4, bbox_to_anchor=(0.5, 1.035),
           handlelength=2.6, columnspacing=2.2)

fig.tight_layout(rect=(0, 0, 1, 0.985), w_pad=1.4, h_pad=1.5)
fig.savefig(OUT, dpi=320, facecolor="white", bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT[:-4] + ".pdf", facecolor="white", bbox_inches="tight", pad_inches=0.04)
fig.savefig(OUT[:-4] + ".svg", facecolor="white", bbox_inches="tight", pad_inches=0.04)

import os
from PIL import Image
im = Image.open(OUT)
print("写出:", OUT, os.path.getsize(OUT), "bytes", im.size,
      "mm=%.1f×%.1f" % (im.size[0] / 320 * 25.4, im.size[1] / 320 * 25.4))

# 自检关键读数
v = [all_scores["max_P%d" % p]["composite_5"] for p in PCTS]
print("max 聚合 综合得分:", ["%.4f" % x for x in v])
print("P99 四支 FPR:", ["%.3f" % all_scores["%s_P99" % a]["fpr"] for a, *_ in AGGS])
