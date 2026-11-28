# -*- coding: utf-8 -*-
"""重绘 fig-seed-stability.png：五项统一口径、5 个随机种子的综合得分点图。
数据取自 mainline_result.json（mean 0.9221, std 0.0083, n_seeds 5）。"""
import os, shutil, statistics
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\style_unified_2026-11-28\output\fig-seed-stability.png"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

VALS = [0.9272, 0.9087, 0.9167, 0.9316, 0.9263]
AVG = statistics.mean(VALS)
SD = float(np.std(np.array(VALS), ddof=0))

WB, HB, DPI = 1750, 760, 330
fig = plt.figure(figsize=(WB / DPI, HB / DPI), dpi=DPI)
fig.patch.set_facecolor("white")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

ax = fig.add_axes([0.128, 0.185, 0.828, 0.680])

xs = np.arange(1, len(VALS) + 1)
ax.axhspan(AVG - SD, AVG + SD, color="#dfe7e4", zorder=1)
ax.axhline(AVG, color="#6f6f6f", ls=":", lw=1.1, zorder=2)
ax.axhline(VALS[0], color="none")

for x, v in zip(xs, VALS):
    ax.plot([x], [v], "o", ms=8.0, mfc="#1f4b52", mec="white", mew=1.0, zorder=4)
    up = v > AVG
    ax.text(x, v + (0.0040 if up else -0.0040), "%.4f" % v,
            ha="center", va="bottom" if up else "top", fontsize=9.0,
            zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.6))

BX = dict(facecolor="white", edgecolor="none", pad=1.8)
ax.text(5.52, AVG + SD, "+1σ", fontsize=8.2, color="#666666", ha="left", va="center", bbox=BX)
ax.text(5.52, AVG, "均值", fontsize=8.2, color="#444444", ha="left", va="center", bbox=BX)
ax.text(5.52, AVG - SD, "−1σ", fontsize=8.2, color="#666666", ha="left", va="center", bbox=BX)

ax.set_xlim(0.45, 6.05)
ax.set_ylim(0.897, 0.942)
ax.set_xticks(xs)
ax.set_xticklabels(["种子 %d" % i for i in xs], fontsize=8.3)
ax.set_ylabel("综合得分", fontsize=9.0)
ax.set_yticks([0.90, 0.91, 0.92, 0.93, 0.94])
ax.tick_params(axis="both", length=3.5, width=0.7, color="#8a8a8a", pad=4, labelsize=8.3)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#8a8a8a")
    ax.spines[s].set_linewidth(0.7)
ax.grid(axis="y", color="#eaeaea", lw=0.6, zorder=0)
ax.set_axisbelow(True)

fig.savefig(OUT, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.06)
fig.savefig(OUT[:-4] + ".pdf", facecolor="white", bbox_inches="tight", pad_inches=0.06)
fig.savefig(OUT[:-4] + ".svg", facecolor="white", bbox_inches="tight", pad_inches=0.06)
print("写出:", OUT, os.path.getsize(OUT), "bytes")
print("均值 %.4f 标准差 %.4f 极差 %.4f" % (AVG, SD, max(VALS) - min(VALS)))
