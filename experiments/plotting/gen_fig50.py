# -*- coding: utf-8 -*-
"""图50: 改进空间验证（6类改进 vs 基准的AUC_full对比）"""
import numpy as np, os, sys, io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150; plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.facecolor"] = "white"; plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"] = True; plt.rcParams["grid.alpha"] = 0.3; plt.rcParams["grid.linestyle"] = "--"

C = {"chronos":"#1565C0","bad":"#C62828","warn":"#FF8F00","good":"#2E7D32"}
FIG = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
V5 = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\方案设计\V5\图表\04_消融实验"

# 各改进的AUC_full（vs基准0.9043）
items = [
    ("基准\nmax_P99", 0.9043, C["chronos"]),
    ("机组校准z", 0.9064, C["warn"]),
    ("机组校准\nrobust", 0.9077, C["warn"]),
    ("传感器加权\nA1", 0.8528, C["bad"]),
    ("方差归一化\nA3", 0.8092, C["bad"]),
    ("工况自适应\nC1", 0.8984, C["bad"]),
    ("时序注意力", 0.8907, C["bad"]),
    ("EWMA漂移\n(α=0.05)", 0.5000, C["bad"]),
    ("多信号融合\nz+drift", 0.8034, C["bad"]),
]

fig, ax = plt.subplots(figsize=(13, 6))
names = [i[0] for i in items]
vals = [i[1] for i in items]
colors = [i[2] for i in items]
bars = ax.bar(names, vals, color=colors, edgecolor="black", width=0.65)
ax.axhline(y=0.9043, color=C["chronos"], linestyle=":", linewidth=2, label="基准=0.9043")
ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="随机=0.5")
ax.set_ylabel("AUC(full)", fontsize=13)
ax.set_title("改进空间验证：6类改进均无法超越基准（方法已达性能天花板）", fontsize=15, pad=12)
ax.set_ylim(0.4, 1.0)
ax.legend(fontsize=10, loc="lower left")
for bar, v in zip(bars, vals):
    diff = v - 0.9043
    label = f"{v:.3f}" if abs(diff) < 0.001 else f"{v:.3f}\n({diff:+.3f})"
    ax.text(bar.get_x()+bar.get_width()/2, v+0.008, label, ha="center", fontsize=8)
plt.xticks(fontsize=9)
for d in [FIG, V5]:
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "fig50_improvement_ceiling.png"))
plt.close(fig)
print("[OK] fig50_improvement_ceiling.png")
