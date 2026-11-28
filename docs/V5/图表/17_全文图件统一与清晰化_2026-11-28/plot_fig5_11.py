# -*- coding: utf-8 -*-
"""5.6 证据图：四机组的分数轨迹、退化起点、全局阈值与机组内自标定阈值、实际告警时点。"""
import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9.6
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"

DATA = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\03_实验数据"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "fig-n01-evidence.png")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

INK = "#1F4B52"
OCHRE = "#A8763E"
GREY = "#8B9297"
HEALTH_FILL = "#DCE5E9"
EARLY_FILL = "#F1E6D7"
LATE_FILL = "#D9B48E"

GTHR = 0.0010165927978232527
R_SELF = 0.05
SEG_HOURS = 60.0 / 3600.0

z = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=False)
S = z["test_scores_max"].astype(float)
Y = z["test_y"].astype(bool)
YL = z["test_yl"].astype(bool)
U = z["test_units"]
units = [int(u) for u in np.unique(U)]


def first_k(s, thr, k=3):
    run = 0
    for i, v in enumerate(s > thr):
        run = run + 1 if v else 0
        if run >= k:
            return i - k + 1
    return -1


rows = []
for u in units:
    m = U == u
    s = S[m]
    n = len(s)
    onset = int(np.argmax(Y[m]))
    late = int(np.argmax(YL[m]))
    thr = float(np.percentile(s[: int(n * R_SELF)], 99))
    al = first_k(s, thr, 3)
    rows.append((s, onset, late, thr, al))

fig, axes = plt.subplots(4, 1, figsize=(7.0, 6.6), sharex=False)
BOX = dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.86)
for ax, u, (s, onset, late, thr, al) in zip(axes, units, rows):
    n = len(s)
    L = np.arange(n) / n * 100.0
    ax.axvspan(0, onset / n * 100, color=HEALTH_FILL, lw=0, alpha=0.55)
    ax.axvspan(onset / n * 100, late / n * 100, color=EARLY_FILL, lw=0, alpha=0.55)
    ax.axvspan(late / n * 100, 100, color=LATE_FILL, lw=0, alpha=0.45)

    pos = s > 0
    ax.plot(L, np.log10(np.where(pos, s, np.nan)), color=INK, lw=0.45, alpha=0.30)
    # 滚动中位数：把逐窗尖峰压掉，露出分数水平的变化
    k = 121
    med = np.array([np.median(s[max(0, i - k // 2): min(n, i + k // 2 + 1)]) for i in range(n)])
    ax.plot(L, np.log10(np.where(med > 0, med, np.nan)), color=INK, lw=1.0)

    ax.axhline(np.log10(GTHR), color=GREY, ls=":", lw=0.9)
    ax.axhline(np.log10(thr), color=OCHRE, ls="--", lw=0.9)
    ax.axvline(onset / n * 100, color="#3A3A3A", ls="-", lw=0.9)

    lo = np.nanmin(np.log10(np.where(pos, s, np.nan)))
    hi = np.nanmax(np.log10(np.where(pos, s, np.nan)))
    hi = max(hi, np.log10(thr)) + 0.35
    lo = min(lo, np.log10(GTHR)) - 0.45
    ax.set_ylim(lo, hi)

    if al >= 0:
        ax.plot([al / n * 100], [np.log10(s[al])], "o", ms=5,
                mfc="white", mec="#1F4B52", mew=1.1, zorder=5)
        delta = al - onset
        # 用 Decimal 四舍五入，避免 9.85 被浮点表示成 9.8499… 而截成 9.8
        hrs = float(Decimal(repr(round(abs(delta) * SEG_HOURS, 6))).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP))
        if delta < 0:
            tag = f"提前 {hrs:.1f} h"
        else:
            tag = f"滞后 {hrs:.1f} h"
        ax.annotate(tag, xy=(al / n * 100, np.log10(s[al])),
                    xytext=(5, 7), textcoords="offset points",
                    fontsize=9.3, color="#1F4B52", bbox=BOX, zorder=6)
    else:
        ax.text(0.982, 0.07, "自标定阈值 0.7999，全程未触发", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9.0, color="#A8763E", bbox=BOX, zorder=6)

    ax.text(0.012, 0.93, f"u{u}　退化起点 {onset / n * 100:.1f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=9.3,
            color="#333333", bbox=BOX, zorder=6)
    ax.set_ylabel("log$_{10}$ 分数", fontsize=9.1)
    ax.tick_params(labelsize=8.6, length=2.4)
    ax.set_xlim(0, 100)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", lw=0.5)

axes[-1].set_xlabel("归一化寿命 / %", fontsize=9.3)

handles = [
    Patch(facecolor=HEALTH_FILL, label="健康段"),
    Patch(facecolor=EARLY_FILL, label="退化段"),
    Patch(facecolor=LATE_FILL, label="晚期段"),
    plt.Line2D([], [], color="#3A3A3A", lw=0.9, label="退化起点"),
    plt.Line2D([], [], color=GREY, ls=":", lw=0.9, label="全局 $P_{99}$ 阈值（验证集 427 窗）"),
    plt.Line2D([], [], color=OCHRE, ls="--", lw=0.9, label="机组内自标定阈值（前 5% 健康窗 $P_{99}$）"),
    plt.Line2D([], [], color="#1F4B52", marker="o", mfc="white", ls="none", ms=5, label="连续 3 窗首告警"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
           fontsize=8.8, bbox_to_anchor=(0.5, -0.008), handlelength=1.6, columnspacing=1.2)
fig.subplots_adjust(left=0.085, right=0.985, top=0.985, bottom=0.155, hspace=0.16)
fig.savefig(OUT, dpi=300, facecolor="white")
fig.savefig(OUT[:-4] + ".pdf", facecolor="white")
fig.savefig(OUT[:-4] + ".svg", facecolor="white")
print("saved", OUT, os.path.getsize(OUT), "B")
