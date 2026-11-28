# -*- coding: utf-8 -*-
"""学位论文图件共享样式：与 redraw_2026-11-27 的现有标准保持一致。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

MM = 1 / 25.4
INK = "#22262A"
TEAL = "#1F4B52"
OCHRE = "#A8763E"
RED = "#A8382C"
SLATE = "#5B7A8C"
GREY = "#8B9297"
LIGHT = "#E3E6E5"
PAPER = "#FFFFFF"

for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)


def use_style(base=9.0):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": base,
        "font.weight": "normal",
        "axes.titlesize": base + 0.5,
        "axes.titleweight": "normal",
        "axes.labelsize": base,
        "axes.labelweight": "normal",
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": base - 0.7,
        "ytick.labelsize": base - 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.fontsize": base - 0.8,
        "legend.frameon": False,
        "grid.color": LIGHT,
        "grid.linewidth": 0.55,
        "grid.linestyle": ":",
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
    })


def staggered_bar_labels(ax, containers, fmt="%.3f", fontsize=7.3,
                         min_gap_fraction=0.06):
    """同组近高柱值按实际高度错层，避免相邻文字相碰或进入图例区。"""
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    for j in range(len(containers[0])):
        bars = sorted((c[j] for c in containers), key=lambda b: b.get_height())
        next_y = float("-inf")
        for bar in bars:
            y = bar.get_height() + 0.012 * span
            y = max(y, next_y)
            ax.text(bar.get_x() + bar.get_width() / 2, y,
                    fmt % bar.get_height(), ha="center", va="bottom",
                    fontsize=fontsize)
            next_y = y + min_gap_fraction * span


def save_figure(fig, stem, tight=True, png_dpi=400):
    """同时保存矢量 PDF/SVG 与高清预览 PNG，字体以 TrueType 内嵌。"""
    out = Path(__file__).resolve().parent / "output"
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(facecolor=PAPER)
    if tight:
        kwargs.update(bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out / f"{stem}.pdf", **kwargs)
    fig.savefig(out / f"{stem}.svg", **kwargs)
    fig.savefig(out / f"{stem}.png", dpi=png_dpi, **kwargs)
    plt.close(fig)
    print(f"saved {stem} -> {out}")
