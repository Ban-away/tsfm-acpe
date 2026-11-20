# -*- coding: utf-8 -*-
# 重绘 fig-framework-arch v4：按实测比例修正框宽与字号，消除溢出与重叠。
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\fig-framework-arch.png")

C_IN, C_ENC, C_REC, C_DEC = "#2166ac", "#1b9e77", "#7570b3", "#d6604d"
EDGE = "#404040"

fig, ax = plt.subplots(figsize=(13.5 / 2.54, 7.6 / 2.54), dpi=600)
ax.set_xlim(0, 100)
ax.set_ylim(2, 100)
ax.axis("off")


def box(x0, x1, y0, y1, title, lines, color, lfs=6.2):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=True,
                           facecolor=color, alpha=0.10, lw=1.0, edgecolor=color))
    ax.text((x0 + x1) / 2, y1 - 3.0, title, ha="center", va="top",
            fontsize=8.5, fontweight="bold", color="#1a1a1a")
    y = y1 - 10.5
    for ln in lines:
        ax.text((x0 + x1) / 2, y, ln, ha="center", va="top", fontsize=lfs, color="#262626")
        y -= 6.5


def harrow(x0, x1, y, label=None, lx=None, ly=None):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=6.5, lw=0.8, color=EDGE,
                                 shrinkA=1.0, shrinkB=1.0))
    if label:
        ax.text(lx if lx is not None else (x0 + x1) / 2,
                ly if ly is not None else y + 1.6,
                label, ha="center", va="bottom", fontsize=7.0, color="#4d4d4d")


def varrow(x, y0, y1, label=None, lx=None, ly=None):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=6.5, lw=0.8, color=EDGE,
                                 shrinkA=1.0, shrinkB=1.0))
    if label:
        ax.text(lx if lx is not None else x + 1.4,
                ly if ly is not None else (y0 + y1) / 2,
                label, ha="right", va="center", fontsize=7.0, color="#4d4d4d", rotation=90)


# 顶层主链（y 58-85）
box(1.5, 16.5, 58, 85, "输入改造", ["窗口 (B,14,W)", "全局标准化", "恒等映射"], C_IN)
box(21.5, 36.5, 58, 85, "骨干编码", ["全解冻微调", "分组注意力", "768 维表征"], C_ENC)
box(41.5, 56.5, 58, 85, "变分隐空间", [r"后验 $\mu,\log\sigma^2$", r"重参数化采样 $z$"], C_REC)
box(61.5, 76.5, 58, 85, "FiLM 调制", [r"$c \rightarrow \gamma,\ \delta$", r"$z\odot(1+\gamma)+\delta$"], C_REC)
box(81.5, 98.5, 58, 85, "解码重构", [r"重构窗口 $\hat{X}$", "(B,14,W)"], C_REC)
harrow(16.5, 21.5, 71.5, "标准化窗口", lx=19.0, ly=50.5)
harrow(36.5, 41.5, 71.5, "窗口表征", lx=39.0, ly=50.5)
harrow(56.5, 61.5, 71.5, r"潜变量 $z$", lx=59.0, ly=50.5)
harrow(76.5, 81.5, 71.5, r"调制 $z'$", lx=79.0, ly=50.5)

# 底层决策链（自右向左，y 15-40）
box(81.5, 98.5, 15, 40, "误差与聚合", ["逐元素误差", "max 聚合 " r"$\rightarrow s_w$"], C_DEC)
box(53.0, 73.0, 15, 40, "阈值与确认", ["验证集 P99 分位", r"连续 $k$ 窗越线"], C_DEC)
box(25.0, 45.0, 15, 40, "告警输出", ["告警时刻", "检测延迟"], C_DEC)
varrow(90.0, 58, 40.5, r"重构窗口 $\hat{X}$", lx=88.6, ly=49.0)
harrow(81.5, 73.5, 27.5, r"$s_w$", lx=77.5, ly=29.0)
harrow(53.0, 45.5, 27.5, "告警", lx=49.2, ly=29.0)

# 工况条件输入
box(1.5, 19.5, 15, 40, r"工况向量 $c$", ["alt, Mach", "TRA, T2"], C_IN, lfs=7.0)
ax.plot([10.5, 10.5, 69.0, 69.0], [40.5, 46.5, 46.5, 54.6], lw=0.8, color=EDGE, solid_capstyle="butt")
ax.add_patch(FancyArrowPatch((69.0, 54.6), (69.0, 57.6), arrowstyle="-|>",
                             mutation_scale=6.5, lw=0.8, color=EDGE, shrinkA=0, shrinkB=1.0))

# 层次标签
ax.text(9.0, 88.0, "输入改造层", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_IN)
ax.text(29.0, 88.0, "骨干编码层", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_ENC)
ax.text(70.0, 88.0, "条件化重构层", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_REC)
ax.text(63.0, 5.0, "检测决策层", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DEC)

fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print(OUT)
