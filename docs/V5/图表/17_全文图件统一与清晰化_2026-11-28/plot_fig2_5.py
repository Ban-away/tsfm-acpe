# -*- coding: utf-8 -*-
"""图 2-5：退化传导路径；统一为深青—赭金—灰蓝的浅色层级。"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from thesis_figure_style import TEAL, OCHRE, SLATE, GREY, use_style, save_figure

use_style(9.2)
fig = plt.figure(figsize=(6.4, 3.15), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
COL_W, GAP, X0 = 0.280, 0.035, 0.045
COLS = [
    (X0, "#F4E9DA", OCHRE),
    (X0 + COL_W + GAP, "#E4EBEF", SLATE),
    (X0 + 2 * (COL_W + GAP), "#E2ECEA", TEAL),
]
H, YS = 0.145, [0.755, 0.580, 0.405, 0.230]
for i, txt in enumerate(["部件退化形式", "物理后果", "传感通道响应"]):
    ax.text(X0 + i * (COL_W + GAP) + COL_W / 2, 0.910, txt,
            ha="center", va="center", fontsize=10.0, color="#333333")
rows = [
    ("压气机流道积垢\n与叶片侵蚀", "通流能力下降\n压气机效率降低", "温度类通道抬升\n（排气温度 $T_{50}$）"),
    ("燃烧室喷嘴结焦\n与火焰筒烧蚀", "燃烧组织破坏\n燃烧效率下降", "温度与流量偏移\n（$T_{50}$、燃油流量）"),
    ("透平叶片蠕变\n热疲劳与高温腐蚀", "气动效率下降\n承压能力降低", "温度与功率变化\n（$T_{50}$、电功率）"),
    ("轴承与齿轮箱\n交变载荷磨损", "机械激励增强\n摩擦损耗上升", "振动类通道抬升\n气路参数响应滞后"),
]
for y, row in zip(YS, rows):
    for (x, fc, ec), txt in zip(COLS, row):
        ax.add_patch(FancyBboxPatch((x, y - H / 2), COL_W, H,
                                    boxstyle="round,pad=0.006,rounding_size=0.018",
                                    linewidth=0.9, edgecolor=ec, facecolor=fc, zorder=2))
        ax.text(x + COL_W / 2, y, txt, ha="center", va="center", fontsize=9.2,
                color="#222222", zorder=3, linespacing=1.5)
    for k in range(2):
        x_from = X0 + k * (COL_W + GAP) + COL_W + 0.006
        x_to = X0 + (k + 1) * (COL_W + GAP) - 0.006
        ax.add_patch(FancyArrowPatch((x_from, y), (x_to, y), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=0.9, color=GREY, zorder=1))
save_figure(fig, "fig-degradation-chain")
