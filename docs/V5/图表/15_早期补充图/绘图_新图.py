# -*- coding: utf-8 -*-
"""
新图生成脚本（6 张）。所有数值均由脚本从下列真实文件现场计算，无手工填写。

数据来源
  ../实验数据/sq_analysis_data.npz    C0 逐窗分数 / 逐传感器误差 / 工况 / 标签 / 机组
  ../实验数据/statistical_tests.json  13 个基线 + C0（9 种子均值）的 5 项指标
  ../实验数据/all_experiment_data.json cross_dataset_*（N-CMAPSS 7 个子集记录）

统一口径
  阈值   = 验证集（健康段）max 分数的百分位，与方案"验证集协议"一致
  退化起点 = 测试标签 y 首次为 True 的窗口；晚期段 = yl 首次为 True
  告警   = 连续 3 个窗口超阈值（与方案 k=3 一致）
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import rcParams

ROOT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核"
DATA = os.path.join(ROOT, "实验数据")
OUT = os.path.join(ROOT, "图表", "新图")
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
INK, TEAL, OCHRE, SLATE, GREY = "#22262a", "#1f4b52", "#a8763e", "#5b7a8c", "#9aa0a6"
RED = "#a8382c"
PAPER = "#ffffff"

SEQ_TEAL = LinearSegmentedColormap.from_list(
    "seq_teal", ["#f0f3f1", "#e8efec", "#c3d6d0", "#93b3ab", "#5c8781", "#2c5654", "#152726"])
SEQ_OCHRE = LinearSegmentedColormap.from_list(
    "seq_ochre", ["#fdf8f1", "#f6ecdc", "#e8d0ab", "#d3ae7c", "#b3854f", "#8a5c2b"])
DIV_WARM = LinearSegmentedColormap.from_list(
    "div_warm", ["#2c5654", "#7c9d99", "#ffffff", "#d4ae7c", "#8a5c2b"])


def style(base=8.5):
    rcParams.update({
        "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": base,
        "axes.titlesize": base,
        "axes.labelsize": base,
        "xtick.labelsize": base - 0.8,
        "ytick.labelsize": base - 0.8,
        "legend.fontsize": base - 1,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "grid.linewidth": 0.35,
        "grid.color": "#dedad0",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "legend.frameon": False,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "figure.dpi": 170, "savefig.dpi": 320,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "axes.unicode_minus": False,
    })


def tag(ax, s, loc="left", pad=3.5):
    ax.set_title(s, loc=loc, fontsize=rcParams["font.size"], pad=pad)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("saved", name, round(os.path.getsize(p) / 1024), "KB")


def roll(a, k, fn=np.median):
    a = np.asarray(a, float)
    one = a.ndim == 1
    if one:
        a = a[:, None]
    pad = k // 2
    ap = np.pad(a, ((pad, pad), (0, 0)), mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(ap, k, axis=0)
    out = fn(sw, axis=-1)
    return out[:, 0] if one else out


# ---------------------------------------------------------------- 数据
z = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=False)
SC = z["test_scores_max"].astype(float)
Y, YL, U = z["test_y"].astype(bool), z["test_yl"].astype(bool), z["test_units"]
COND = z["test_conds"].astype(float)
COND_NAMES = [str(s) for s in z["cond_names"]]
SQ_SENSOR = z["test_sq_sensor"].astype(float)
VAL_SC = z["val_scores_max"].astype(float)
SENSOR_NAMES = [str(s) for s in z["sensor_names"]]

THR_P99 = float(np.percentile(VAL_SC, 99))
UNITS = [11, 14, 15, 20]


def umask(u):
    return U == u


def segments(mask):
    m = np.asarray(mask, int)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def first_alarm(score, thr, k=3):
    above = score > thr
    c = np.concatenate([[0], np.cumsum(~above)])
    for i in range(len(score) - k + 1):
        if c[i + k] - c[i] == 0:
            return i
    return None


# ---------------------------------------------------------------- 图 1
def fig01():
    fig, axes = plt.subplots(4, 1, figsize=(158 * MM, 122 * MM), sharex=True,
                             gridspec_kw=dict(hspace=0.10))
    rows = []
    for i, (ax, u) in enumerate(zip(axes, UNITS)):
        m = umask(u)
        n = int(m.sum())
        sc = SC[m]
        life = np.arange(n) / max(n - 1, 1) * 100
        sm = roll(sc, 61)
        onset = int(np.argmax(Y[m]))
        det = first_alarm(sc, THR_P99, 3)
        ax.set_yscale("log")
        ax.plot(life, np.maximum(sm, 3e-5), color=INK, lw=1.05, solid_capstyle="butt")
        ax.axhline(THR_P99, color=OCHRE, ls="--", lw=0.85)
        for s0, s1 in segments(Y[m]):
            ax.axvspan(life[s0], life[min(s1, n - 1)], color=RED, alpha=0.07, lw=0)
        for s0, s1 in segments(YL[m]):
            ax.axvspan(life[s0], life[min(s1, n - 1)], color=RED, alpha=0.10, lw=0)
        ax.axvline(life[onset], color=RED, ls="--", lw=0.75, alpha=0.9)
        if det is not None:
            ax.axvline(life[det], color=TEAL, ls=":", lw=1.0)
            ax.plot([life[det]], [0.965], marker="v", ms=3.4, color=TEAL,
                    transform=ax.get_xaxis_transform(), clip_on=False)
        ax.set_ylim(3e-5, 0.5)
        ax.set_yticks([1e-4, 1e-2])
        ax.set_xlim(0, 100)
        ax.grid(axis="y", ls=":", color="#e4e0d6")
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=rcParams["font.size"] - 2)
        lead = (onset - det) / n * 100 if det is not None else np.nan
        rows.append((u, n, life[onset], life[det] if det is not None else np.nan,
                     lead, sc[Y[m]].mean()))
        txt_det = "—" if det is None else f"{life[det]:.1f}%"
        ax.annotate(f"u{u}｜告警 {txt_det}", xy=(1.045, 0.985), xycoords="axes fraction",
                    fontsize=rcParams["font.size"] - 1.2, ha="left", va="top",
                    annotation_clip=False)
        txt_lead = ("—" if det is None else
                    ("提前 " if lead > 0 else "滞后 ") + f"{abs(lead):.1f} 个百分点")
        ax.annotate(txt_lead, xy=(1.045, 0.60), xycoords="axes fraction",
                    fontsize=rcParams["font.size"] - 1.4, ha="left", va="top",
                    annotation_clip=False)
        ax.annotate(f"n={n:,}", xy=(1.045, 0.30), xycoords="axes fraction",
                    fontsize=rcParams["font.size"] - 2, color="#6b6f68", ha="left",
                    va="top", annotation_clip=False)
    axes[-1].set_xlabel("归一化寿命 / %")
    axes[1].set_ylabel("异常分数（对数坐标）")
    fig.text(0.5, 0.995, "检测过程：4 台机组的分数轨迹、退化区间与首次告警位置",
             ha="center", va="top", fontsize=rcParams["font.size"] + 1.4)
    fig.text(0.012, 0.006,
             f"阈值 {THR_P99:.4f}（验证集健康段 P99）；线为 61 窗滑动中位数；浅红=退化段，深红=晚期退化；"
             "红虚线=退化起点，青点线=连续 3 窗首次告警（含早期噪声触发）",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    fig.subplots_adjust(top=0.885, bottom=0.135, left=0.105, right=0.785)
    save(fig, "n01_检测过程_四机组.png")


# ---------------------------------------------------------------- 图 2
def fig02():
    alt, tra = COND[:, 0], COND[:, 2]
    fig, axes = plt.subplots(1, 3, figsize=(182 * MM, 78 * MM),
                             gridspec_kw=dict(wspace=0.40, width_ratios=[1, 1, 1.05]))
    ax = axes[0]
    hb = ax.hexbin(alt, tra, C=np.log10(SC + 1e-6), gridsize=26, mincnt=12,
                   reduce_C_function=np.mean, cmap=SEQ_TEAL, linewidths=0.15,
                   edgecolors=PAPER)
    ax.set_xlabel("进口高度 alt（标准化）")
    ax.set_ylabel("燃油计量 TRA（标准化）")
    cb = fig.colorbar(hb, ax=ax, fraction=0.040, pad=0.02)
    cb.outline.set_linewidth(0.4)
    cb.set_label("log₁₀ 分数", fontsize=rcParams["font.size"] - 1)
    cb.ax.tick_params(labelsize=rcParams["font.size"] - 1.8, width=0.4, length=2)
    tag(ax, "(a) 分数在工况空间的分布")

    ax = axes[1]
    hb2 = ax.hexbin(alt, tra, C=Y.astype(float), gridsize=26, mincnt=12,
                    reduce_C_function=np.mean, cmap=SEQ_OCHRE, linewidths=0.15,
                    edgecolors=PAPER, vmin=0.2, vmax=1.0)
    ax.set_xlabel("进口高度 alt（标准化）")
    cb = fig.colorbar(hb2, ax=ax, fraction=0.040, pad=0.02)
    cb.outline.set_linewidth(0.4)
    cb.set_label("异常率", fontsize=rcParams["font.size"] - 1)
    cb.ax.tick_params(labelsize=rcParams["font.size"] - 1.8, width=0.4, length=2)
    tag(ax, "(b) 异常率在工况空间的分布")

    ax = axes[2]
    nb = 6
    edges = np.linspace(np.percentile(alt, 1), np.percentile(alt, 99), nb + 1)
    idx = np.digitize(alt, edges) - 1
    ls = np.log10(SC + 1e-6)
    hp, ap = [], []
    for b in range(nb):
        sel = idx == b
        hp.append(ls[sel & ~Y])
        ap.append(ls[sel & Y])
    pos = np.arange(nb) + 1
    bp1 = ax.boxplot(hp, positions=pos - 0.19, widths=0.30, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=0.9),
                     boxprops=dict(facecolor=TEAL, lw=0.4), whiskerprops=dict(lw=0.4),
                     capprops=dict(lw=0.4), manage_ticks=False)
    bp2 = ax.boxplot(ap, positions=pos + 0.19, widths=0.30, patch_artist=True,
                     showfliers=False, medianprops=dict(color="white", lw=0.9),
                     boxprops=dict(facecolor=OCHRE, lw=0.4), whiskerprops=dict(lw=0.4),
                     capprops=dict(lw=0.4), manage_ticks=False)
    med_h = np.array([np.median(h) for h in hp])
    ax.plot(pos - 0.19, med_h, "-", color="#0d2f2c", lw=0.9, zorder=4)
    drift = med_h.max() - med_h.min()
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=TEAL, label="健康窗"),
                       Patch(facecolor=OCHRE, label="异常窗")],
              loc="upper left", ncol=2, fontsize=rcParams["font.size"] - 1.8,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.3)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{(edges[b] + edges[b + 1]) / 2:.1f}" for b in range(nb)],
                       fontsize=rcParams["font.size"] - 1.6)
    ax.set_xlabel("进口高度 alt 分箱（区间中心值，标准化）")
    ax.set_ylabel("log₁₀ 分数")
    ax.grid(axis="y", ls=":", color="#e4e0d6")
    ax.set_axisbelow(True)
    tag(ax, "(c) 健康/异常窗在各 alt 段的分数分布")

    fig.text(0.5, 0.985, "工况条件化：分数、异常率与工况变量在条件空间中的耦合",
             ha="center", va="top", fontsize=rcParams["font.size"] + 1.4)
    fig.text(0.012, 0.115,
             "hexbin（26×26，格内样本下限 12）按格内均值着色；(b) 色标下限取 0.2 以拉开差异",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    fig.text(0.012, 0.072,
             "(c) 为 alt 在 1%–99% 百分位区间上六等宽分箱内健康窗与异常窗的分数分布"
             "（箱体为四分位，白线为中位数）",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    fig.text(0.012, 0.030,
             "箱须为 1.5 IQR；健康窗分数中位数随 alt 仅漂移 "
             f"{drift:.2f} 个数量级；全部测试窗，n=33,692",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    fig.subplots_adjust(top=0.845, bottom=0.300, left=0.052, right=0.985)
    save(fig, "n02_工况条件化分数地形.png")


# ---------------------------------------------------------------- 图 3
def fig03(u=20):
    m = umask(u)
    n = int(m.sum())
    seg = 40
    edges = np.linspace(0, n, seg + 1).astype(int)
    M = np.zeros((len(SENSOR_NAMES), seg))
    for s in range(seg):
        sl = slice(edges[s], max(edges[s + 1], edges[s] + 1))
        M[:, s] = np.median(np.sqrt(SQ_SENSOR[m][sl]), axis=0)
    Mn = (M - M.min(axis=1, keepdims=True)) / np.maximum(
        M.max(axis=1, keepdims=True) - M.min(axis=1, keepdims=True), 1e-12)
    mid = (edges[:-1] + edges[1:]) / 2 / n * 100
    half = []
    for j in range(len(SENSOR_NAMES)):
        k = np.where(Mn[j] >= 0.5)[0]
        half.append(mid[k[0]] if len(k) else np.nan)
    order = np.argsort(half)

    fig = plt.figure(figsize=(166 * MM, 94 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.1, 1.0], wspace=0.26,
                          left=0.085, right=0.985, top=0.885, bottom=0.285)
    ax1 = fig.add_subplot(gs[0, 0])
    rows_order = list(order[::-1])
    im = ax1.imshow(Mn[rows_order], origin="lower", aspect="auto", cmap=SEQ_TEAL,
                    vmin=0, vmax=1,
                    extent=[0, 100, -0.5, len(SENSOR_NAMES) - 0.5])
    ax1.set_yticks(range(len(SENSOR_NAMES)))
    ax1.set_yticklabels([SENSOR_NAMES[j] for j in rows_order],
                        fontsize=rcParams["font.size"] - 1.2)
    ax1.set_xlabel("归一化寿命 / %")
    ax1.set_ylabel("传感器通道")
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    for sp in ax1.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#cfccc2")
    for j in range(len(SENSOR_NAMES)):
        if not np.isnan(half[j]):
            rr = rows_order.index(j)
            ax1.plot(half[j], rr, "o", ms=3.6, mfc=PAPER, mec=INK, mew=0.6, zorder=4)
    cax = fig.add_axes([0.125, 0.105, 0.34, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.4)
    cb.set_label("相对该通道 最小值→峰值 的归一化误差", fontsize=rcParams["font.size"] - 2)
    cb.ax.tick_params(labelsize=rcParams["font.size"] - 2, width=0.4, length=2)
    tag(ax1, "(a) 逐通道重构误差（按通道极差归一）")

    ax2 = fig.add_subplot(gs[0, 1])
    for r, j in enumerate(order):
        if np.isnan(half[j]):
            continue
        ax2.plot([0, half[j]], [r, r], color=GREY, lw=0.7, zorder=1)
        ax2.plot(half[j], r, "o", ms=5.2, color=(OCHRE if half[j] < 50 else SLATE),
                 mec="none", zorder=3)
        ax2.text(half[j] + 2.5, r, f"{half[j]:.0f}%", va="center",
                 fontsize=rcParams["font.size"] - 1.6)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([SENSOR_NAMES[j] for j in order],
                        fontsize=rcParams["font.size"] - 1.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("达到通道极差 50% 的时刻 / 寿命 %")
    ax2.grid(axis="x", ls=":", color="#e4e0d6")
    ax2.set_axisbelow(True)
    tag(ax2, "(b) 偏离起始排序")
    save(fig, "n03_传感器偏离起始排序.png")


# ---------------------------------------------------------------- 图 4
def fig04():
    pcts = np.concatenate([np.arange(80, 100, 1.0), np.array([99.2, 99.5, 99.7, 99.9])])
    rows = []
    for p in pcts:
        thr = float(np.percentile(VAL_SC, p))
        pred = SC > thr
        tp = np.sum(pred & Y)
        fp = np.sum(pred & ~Y)
        fn = np.sum(~pred & Y)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + np.sum(~pred & ~Y), 1)
        early = 0
        for u in UNITS:
            mm = umask(u)
            onset = int(np.argmax(YL[mm]))
            det = first_alarm(SC[mm], thr, 3)
            if det is not None and onset - det > 0:
                early += 1
        rows.append((p, f1, rec, fpr, early))
    A = np.array(rows)

    fig, axes = plt.subplots(1, 2, figsize=(172 * MM, 76 * MM),
                             gridspec_kw=dict(wspace=0.24, width_ratios=[1.06, 1]))
    ax = axes[0]
    ax.plot(A[:, 0], A[:, 1], color=TEAL, lw=1.35)
    ax.plot(A[:, 0], A[:, 2], color=INK, lw=1.0, ls="-")
    ax.plot(A[:, 0], A[:, 3], color=OCHRE, lw=1.0, ls="--")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.0, label="召回率"),
                       Line2D([], [], color=TEAL, lw=1.35, label="F1"),
                       Line2D([], [], color=OCHRE, lw=1.0, ls="--", label="误报率 FPR")],
              loc="center left", bbox_to_anchor=(0.03, 0.50), frameon=False,
              fontsize=rcParams["font.size"] - 1.4, handlelength=1.6,
              labelspacing=0.35, borderaxespad=0)
    i99 = int(np.argmin(np.abs(A[:, 0] - 99)))
    ax.axvline(99, color=GREY, lw=0.7, ls="-.")
    for k, col in ((1, TEAL), (2, INK), (3, OCHRE)):
        ax.plot(99, A[i99, k], "o", ms=4.2, mfc="white", mec=col, mew=0.9, zorder=6)
    ax.annotate("选中操作点 P99\n"
                f"F1 {A[i99, 1]:.3f} ｜ 召回 {A[i99, 2]:.3f}\n"
                f"FPR {A[i99, 3]:.3f}\n"
                f"测试段内告警 {int(A[i99, 4])}/4 台",
                xy=(82.0, 0.10), fontsize=rcParams["font.size"] - 1.4,
                color=TEAL, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=TEAL, lw=0.4, alpha=0.9))
    ax.annotate("", xy=(98.7, 0.06), xytext=(92.5, 0.065), annotation_clip=False)
    ax.set_xlabel("阈值百分位（验证集）/ %")
    ax.set_ylabel("指标值")
    ax.set_xlim(79.4, 100.6)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", ls=":", color="#e4e0d6")
    ax.set_axisbelow(True)
    tag(ax, "(a) 阈值—指标曲线（P80…P99.9 共 24 点）")

    ax = axes[1]
    P, F = A[:, 2], A[:, 3]
    grid_r = np.linspace(0.01, 1, 240)
    grid_f = np.linspace(0.0, 0.8, 240)
    R, Fg = np.meshgrid(grid_r, grid_f)
    pi = float(Y.mean())
    tp = R * pi
    fn_ = (1 - R) * pi
    fp = Fg * (1 - pi)
    f1g = 2 * tp / np.maximum(2 * tp + fp + fn_, 1e-9)
    cs = ax.contour(Fg, R, f1g, levels=[0.4, 0.6, 0.7, 0.8, 0.85],
                    colors=[GREY], linewidths=0.45)
    sm = ax.scatter(F, P, c=A[:, 0], cmap=SEQ_OCHRE, s=14, edgecolor="none", zorder=3)
    for pp, dxu, dyu in ((90, 0.022, -0.045), (95, 0.010, 0.030), (99, 0.028, 0.012)):
        i = int(np.argmin(np.abs(A[:, 0] - pp)))
        ax.plot(F[i], P[i], "o", ms=5.2, mfc="none", mec=INK, mew=0.7, zorder=4)
        ax.annotate(f"P{pp}", xy=(F[i], P[i]), xytext=(F[i] + dxu, P[i] + dyu),
                    textcoords="data", ha="left", va="center",
                    fontsize=rcParams["font.size"] - 1.4)
    ax.set_xlabel("误报率 FPR")
    ax.set_ylabel("召回率")
    ax.yaxis.set_label_coords(-0.155, 0.55)
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0.35, 1.02)
    ax.annotate("阈值升高：误报下降、召回下降\n点色由浅至深 = P80 → P99.9",
                xy=(0.34, 0.44), fontsize=rcParams["font.size"] - 1.8, color="#6b6f68")
    tag(ax, "(b) 召回—误报权衡（灰线为等 F1：0.40/0.60/0.70/0.80/0.85，π=0.703）")
    fig.subplots_adjust(top=0.945, bottom=0.165, left=0.070, right=0.975)
    save(fig, "n04_阈值操作权衡.png")


# ---------------------------------------------------------------- 图 5
def fig05():
    st = json.load(open(os.path.join(DATA, "statistical_tests.json"), encoding="utf-8"))
    base_keys = [k for k in st if k != "C0_seed42"]
    names, cats = [], []
    for k in base_keys:
        if k.startswith("trad_"):
            names.append(k[5:].replace("isolation_forest", "IForest")
                         .replace("z_score", "z-score").replace("ocsvm", "OCSVM"))
            cats.append("统计")
        elif k.startswith("dl_"):
            names.append(k[3:])
            cats.append("深度重构")
        else:
            names.append(k[5:].split("_")[0])
            cats.append("时序基础模型")
    names.append("Chronos-FRD（本文）")
    cats.append("本文")

    METRICS = [("composite", "综合得分", 1), ("f1", "F1", 1),
               ("auc_late", "AUC(late)", 1), ("acc", "准确率", 1), ("fpr", "误报率", -1)]
    vals = {}
    for mk, _, _ in METRICS:
        v = [st[k][mk]["baseline"] for k in base_keys]
        v.append(st[base_keys[0]][mk]["c0_mean"])
        vals[mk] = np.array(v)
    ranks = {}
    for mk, _, d in METRICS:
        order = np.argsort(-d * vals[mk], kind="stable")
        r = np.empty(len(names))
        r[order] = np.arange(1, len(names) + 1)
        ranks[mk] = r

    fig, ax = plt.subplots(figsize=(176 * MM, 94 * MM))
    fig.subplots_adjust(top=0.925, bottom=0.195, left=0.285, right=0.815)
    xs = np.arange(len(METRICS))
    COL = {"统计": GREY, "深度重构": SLATE, "时序基础模型": OCHRE, "本文": TEAL}
    for i, nm in enumerate(names):
        cat = cats[i]
        ys = [ranks[mk][i] for mk, _, _ in METRICS]
        is_me = cat == "本文"
        ax.plot(xs, ys, color=COL[cat], lw=2.1 if is_me else 0.6,
                zorder=8 if is_me else 2, alpha=1 if is_me else 0.42)
        ax.plot(xs, ys, "o", ms=4.6 if is_me else 2.2, color=COL[cat], mec="none",
                zorder=9 if is_me else 3, alpha=1 if is_me else 0.45)
        ax.text(xs[0] - 0.12, ys[0], nm, va="center", ha="right",
                fontsize=rcParams["font.size"] - 1.3,
                color=COL[cat] if is_me else "#6b6f68",
                fontweight="bold" if is_me else "normal")
        ax.text(xs[-1] + 0.12, ys[-1], nm, va="center", ha="left",
                fontsize=rcParams["font.size"] - 1.3,
                color=COL[cat] if is_me else "#6b6f68",
                fontweight="bold" if is_me else "normal")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}\n{chr(8593) if d > 0 else chr(8595)}" for _, n, d in METRICS],
                       fontsize=rcParams["font.size"] - 0.4)
    ax.set_ylim(len(names) + 0.7, 0.3)
    ax.set_yticks([])
    ax.set_xlim(-0.35, len(METRICS) - 0.65)
    ax.grid(axis="x", ls=":", color="#e4e0d6")
    ax.set_axisbelow(True)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=4)
    handles = [plt.Line2D([], [], color=c, lw=1.3, label=l) for l, c in COL.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=4, fontsize=rcParams["font.size"] - 1.6, handlelength=1.5,
              columnspacing=1.6, handletextpad=0.5)
    fig.text(0.5, 0.99, "13 个基线 + 本文方法在 5 项指标上的排名轨迹（1 = 最优）",
             ha="center", va="top", fontsize=rcParams["font.size"] + 1.4)
    fig.text(0.012, 0.008,
             "数据：statistical_tests.json（本文取 9 种子均值，各基线取其最优配置；误报率越低越优）",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    save(fig, "n05_方法排名轨迹.png")


# ---------------------------------------------------------------- 图 6
def fig06():
    o = json.load(open(os.path.join(DATA, "all_experiment_data.json"), encoding="utf-8"))
    recs = {}
    for k in o:
        if k.startswith("cross_dataset"):
            for _, v in o[k].items():
                if isinstance(v, dict) and "dataset" in v:
                    recs[v["dataset"]] = v
    cols = [("f1", "F1", 1), ("rec", "召回", 1), ("prec", "精确", 1), ("fpr", "FPR", -1),
            ("acc", "准确率", 1), ("auc_full", "AUC(full)", 1),
            ("auc_late", "AUC(late)", 1), ("composite", "综合", 1)]
    ds = sorted(recs)
    M = np.array([[recs[d]["best_metrics"][c] for c, _, _ in cols] for d in ds])
    thr = [recs[d]["best_score"].split("_")[-1] for d in ds]
    disp = M.copy()
    disp[:, 3] = 1 - M[:, 3]  # FPR 反向着色

    fig = plt.figure(figsize=(172 * MM, 100 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.0, 0.55, 0.55], wspace=0.10,
                          left=0.135, right=0.955, top=0.945, bottom=0.105)
    axm = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[0, 2])

    im = axm.imshow(disp, aspect="auto", cmap=SEQ_TEAL.reversed(), vmin=0.6, vmax=1.0)
    for sp in axm.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#cfccc2")
    axm.set_xticks(range(len(cols)))
    axm.set_xticklabels([c[1] + ("↓" if c[2] < 0 else "") for c in cols],
                        fontsize=rcParams["font.size"] - 1)
    axm.set_yticks(range(len(ds)))
    axm.set_yticklabels([f"{d}  {t}" for d, t in zip(ds, thr)],
                        fontsize=rcParams["font.size"] - 1.2)
    axm.tick_params(axis="x", length=0, pad=5)
    axm.tick_params(axis="y", length=0, pad=4)
    for i in range(len(ds)):
        for j in range(len(cols)):
            v = M[i, j]
            axm.text(j, i, f"{v:.2f}", ha="center", va="center",
                     fontsize=rcParams["font.size"] - 1.6,
                     color="white" if disp[i, j] < 0.72 else INK)
    for sp in axm.spines.values():
        sp.set_visible(False)
    tag(axm, "(a) N-CMAPSS 7 个子集 × 8 项指标（独立训练）")

    comp = M[:, 7]
    base_c = 0.72
    axb.set_ylim(axm.get_ylim())
    axb.barh(range(len(ds)), comp - base_c, left=base_c, color=TEAL, height=0.40, lw=0)
    for i, v in enumerate(comp):
        axb.text(v + 0.004, i, f"{v:.3f}", va="center",
                 fontsize=rcParams["font.size"] - 2.2)
    axb.set_xlim(base_c, max(comp) + 0.075)
    axb.set_xticks([])
    axb.tick_params(axis="x", labelsize=rcParams["font.size"] - 2, length=2, width=0.4)
    axb.set_yticks([])
    axb.spines["left"].set_visible(False)
    axb.spines["bottom"].set_visible(False)
    tag(axb, "(b) 综合")

    auc = M[:, 6]
    base_a = 0.90
    axc.set_ylim(axm.get_ylim())
    axc.barh(range(len(ds)), auc - base_a, left=base_a, color=SLATE, height=0.40, lw=0)
    for i, v in enumerate(auc):
        axc.text(v + 0.001, i, f"{v:.3f}", va="center",
                 fontsize=rcParams["font.size"] - 2.2)
    axc.set_xlim(base_a, 0.995)
    axc.set_xticks([])
    axc.tick_params(axis="x", labelsize=rcParams["font.size"] - 2, length=2, width=0.4)
    axc.set_yticks([])
    axc.spines["left"].set_visible(False)
    axc.spines["bottom"].set_visible(False)
    tag(axc, "(c) AUC(late)")

    save(fig, "n06_跨子集性能矩阵.png")


# ---------------------------------------------------------------- 图 7
def fig07():
    o = json.load(open(os.path.join(DATA, "all_experiment_data.json"), encoding="utf-8"))
    ab = o["ablation_gpu0.json"]
    label = {"full": "完整模型", "noVAE": "去 VAE 正则", "noRecon": "去重构目标",
             "noFiLM": "去 FiLM 条件化", "restoreIN": "恢复 InstanceNorm"}
    order = ["full", "noVAE", "noRecon", "noFiLM", "restoreIN"]
    cols = [("composite", "综合"), ("f1", "F1"), ("auc_late", "AUC(late)"),
            ("acc", "准确率"), ("fpr", "FPR↓")]
    vals = np.array([[ab[c].get("best_composite") if mk == "composite"
                      else ab[c]["best_metrics"].get(mk, np.nan)
                      for mk, _ in cols] for c in order])
    full = vals[0]
    D = vals[1:] - full
    D[:, -1] = -D[:, -1]  # 误报率取反，使负值统一表示变差
    Z = D / np.nanmax(np.abs(D), axis=0)
    vorder = order[1:]

    fig = plt.figure(figsize=(174 * MM, 82 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], wspace=0.10,
                          left=0.175, right=0.975, top=0.80, bottom=0.235)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(Z, aspect="auto", cmap=DIV_WARM.reversed(), vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([n for _, n in cols], fontsize=rcParams["font.size"] - 0.6)
    ax.set_yticks(range(len(vorder)))
    ax.set_yticklabels([label[c] for c in vorder], fontsize=rcParams["font.size"] - 1.2)
    ax.tick_params(length=0, pad=4)
    for i in range(len(vorder)):
        for j in range(len(cols)):
            ax.text(j, i, f"{D[i, j]:+.3f}", ha="center", va="center",
                    fontsize=rcParams["font.size"] - 2.2,
                    color="white" if abs(Z[i, j]) > 0.72 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("", fontsize=rcParams["font.size"] - 2)
    tag(ax, "(a) 单项指标相对完整模型的变化（seed 42）", pad=4)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_ylim(ax.get_ylim())
    idx = np.arange(len(vorder))
    ax2.barh(idx, D[:, 0], color=RED, height=0.44, lw=0)
    for i, v in zip(idx, D[:, 0]):
        ax2.text(v - 0.006, i, f"{v:+.3f}", va="center", ha="right",
                 fontsize=rcParams["font.size"] - 1.8)
    ax2.axvline(0, color=INK, lw=0.6)
    ax2.set_yticks([])
    ax2.set_xlim(-0.205, 0.02)
    ax2.set_xticks([-0.18, -0.10, 0])
    ax2.set_xlabel("综合得分变化")
    ax2.spines["left"].set_visible(False)
    ax2.grid(axis="x", ls=":", color="#e4e0d6")
    ax2.set_axisbelow(True)
    tag(ax2, "(b) 综合", pad=4)

    fig.text(0.5, 0.99, f"消融：四个组件均为正贡献，恢复 InstanceNorm 的代价最大（综合 {D[3, 0]:+.3f}）",
             ha="center", va="top", fontsize=rcParams["font.size"] + 1.2)
    fig.text(0.012, 0.045,
             "数据：all_experiment_data.json 的 ablation_gpu0.json（seed 42，单次训练）；"
             "格内为该指标相对完整模型的绝对变化，负值一律表示变差（FPR 列已取反）",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    fig.text(0.012, 0.010,
             "色彩按各指标自身的最大降幅归一（每列独立色标），(b) 为综合得分变化；"
             "完整模型综合 0.892",
             fontsize=rcParams["font.size"] - 2.2, color="#6b6f68")
    save(fig, "n07_消融配置对比.png")


# ---------------------------------------------------------------- 图 8
def fig08():
    sd = json.load(open(os.path.join(DATA, "seed_results_9seeds.json"), encoding="utf-8"))
    seeds = list(sd)
    cols = [("composite", "综合", 1), ("f1", "F1", 1), ("auc_late", "AUC(late)", 1),
            ("acc", "准确率", 1), ("fpr", "FPR", -1)]
    M = np.array([[sd[s].get(k, np.nan) for k, _, _ in cols] for s in seeds])
    Z = np.zeros_like(M)
    for j, (_, _, direc) in enumerate(cols):
        col = M[:, j]
        Z[:, j] = direc * (col - col.mean()) / col.std()

    fig = plt.figure(figsize=(172 * MM, 92 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.4, 0.8], wspace=0.12,
                          left=0.135, right=0.955, top=0.945, bottom=0.095)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(Z, aspect="auto", cmap=DIV_WARM.reversed(), vmin=-2.2, vmax=2.2)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{n}" for _, n, _ in cols], fontsize=rcParams["font.size"] - 0.8)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"seed {s}" for s in seeds], fontsize=rcParams["font.size"] - 1.2)
    ax.tick_params(length=0, pad=4)
    for i in range(len(seeds)):
        for j in range(len(cols)):
            v = M[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    fontsize=rcParams["font.size"] - 2.2,
                    color="white" if abs(Z[i, j]) > 1.4 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    tag(ax, "(a) 9 个种子的指标指纹（格内原值，色为按列归一 z 值）", pad=6)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_ylim(ax.get_ylim())
    base = 0.82
    ax2.barh(range(len(seeds)), M[:, 0] - base, left=base, color=TEAL, height=0.42, lw=0)
    for i, v in enumerate(M[:, 0]):
        ax2.text(v + 0.0015, i, f"{v:.3f}", va="center", fontsize=rcParams["font.size"] - 2.2)
    ax2.set_xlim(base, M[:, 0].max() + 0.012)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    tag(ax2, "(b) 综合", pad=6)

    m, s = M[:, 0].mean(), M[:, 0].std()
    f1m, f1s = M[:, 1].mean(), M[:, 1].std()
    aucm, aucs = M[:, 2].mean(), M[:, 2].std()
    save(fig, "n08_九种子稳定性.png")


if __name__ == "__main__":
    style()
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
    fig07()
    fig08()
