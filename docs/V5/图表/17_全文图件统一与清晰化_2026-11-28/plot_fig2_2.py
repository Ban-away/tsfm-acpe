# -*- coding: utf-8 -*-
"""图 2-2：十四通道物理类型；统一配色与字体，内容保持不变。"""
import sys
import matplotlib.pyplot as plt
from matplotlib import patches
from thesis_figure_style import TEAL, OCHRE, SLATE, use_style, save_figure

use_style(9.0)
FIG_W, FIG_H = 5.9, 1.98
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
COLORS = [TEAL, OCHRE, SLATE, "#6B777D"]
GROUPS = [
    ("温度", "4 路", "T24 · T30 · T48 · T50", "压气机与涡轮各出口总温"),
    ("压力", "7 路", "P2 · P15 · P21 · P24 · Ps30 · P40 · P50", "沿气路逐级静压，反映通流能力与流阻"),
    ("转速", "2 路", "Nf · Nc", "风扇与核心机转速，刻画运行点"),
    ("流量", "1 路", "Wf", "燃油供给量，反映负荷需求"),
]
LAB_X0, LAB_X1 = 0.018, 0.158
BAR_X0, BAR_X1 = 0.170, 0.672
NOTE_X, BAR_H = 0.692, 0.150
YS = [0.808, 0.588, 0.368, 0.148]
checks = []
for (name, cnt, chans, note), color, y in zip(GROUPS, COLORS, YS):
    ax.add_patch(patches.FancyBboxPatch(
        (LAB_X0, y - BAR_H / 2), LAB_X1 - LAB_X0, BAR_H,
        boxstyle=patches.BoxStyle("Round", pad=0, rounding_size=0.012),
        ec="none", fc=color, alpha=0.14, zorder=1))
    ax.text((LAB_X0 + LAB_X1) / 2, y + 0.032, name, ha="center", va="center",
            fontsize=9.2, color=color, zorder=3)
    ax.text((LAB_X0 + LAB_X1) / 2, y - 0.036, cnt, ha="center", va="center",
            fontsize=7.4, color="#444444", zorder=3)
    ax.add_patch(patches.FancyBboxPatch(
        (BAR_X0, y - BAR_H / 2), BAR_X1 - BAR_X0, BAR_H,
        boxstyle=patches.BoxStyle("Round", pad=0, rounding_size=0.012),
        ec="none", fc=color, zorder=2))
    t = ax.text((BAR_X0 + BAR_X1) / 2, y, chans, ha="center", va="center",
                fontsize=7.8, color="white", zorder=3)
    checks.append((t, BAR_X0 + 0.010, BAR_X1 - 0.010, f"带:{name}"))
    t = ax.text(NOTE_X, y, note, ha="left", va="center",
                fontsize=7.2, color="#555555", zorder=3)
    checks.append((t, NOTE_X, 0.995, f"注:{name}"))
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
bad = []
for t, x0, x1, tag in checks:
    bb = t.get_window_extent(renderer=renderer)
    if bb.width / fig.dpi > (x1 - x0) * FIG_W:
        bad.append((tag, bb.width / fig.dpi, (x1 - x0) * FIG_W))
if bad:
    plt.close(fig)
    raise RuntimeError(f"文字越界: {bad}")
save_figure(fig, "fig-sensor-channels")
