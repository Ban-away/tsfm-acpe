# -*- coding: utf-8 -*-
"""重绘学位论文图 4-1、5-3、5-4、5-5、5-6。

原则：只保留读图必需的信息；解释由正文和图注承担。
数据来源：论文表格、既有阈值分析 NPZ、UCI-MGT 与 Independent 原始数据及指标汇总。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
MM = 1 / 25.4
INK = "#22262a"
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

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.size": 9,
    "font.weight": "normal",
    "axes.titlesize": 9.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 9,
    "axes.labelweight": "normal",
    "axes.linewidth": 0.7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 8.2,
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


def save(fig, stem, tight=True):
    kwargs = dict(facecolor=PAPER)
    if tight:
        kwargs.update(bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT / f"{stem}.pdf", **kwargs)
    fig.savefig(OUT / f"{stem}.svg", **kwargs)
    fig.savefig(OUT / f"{stem}.png", dpi=360, **kwargs)
    plt.close(fig)
    print("saved", stem)


def clean_axes(ax, axis="y"):
    ax.grid(axis=axis)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------- 图 4-1
def draw_film_structure():
    fig = plt.figure(figsize=(135 * MM, 70 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 70)
    ax.axis("off")

    def box(x, y, w, h, title, formula, edge=TEAL, tint="#F2F6F5", title_fs=9.4, formula_fs=9.0):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=1.2",
            linewidth=0.9, edgecolor=edge, facecolor=tint,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_fs, color=INK)
        ax.text(x + w / 2, y + h * 0.30, formula, ha="center", va="center",
                fontsize=formula_fs, color=INK)
        return (x, y, w, h)

    def right_arrow(b1, b2, color=INK):
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        y = y1 + h1 / 2
        ax.add_patch(FancyArrowPatch(
            (x1 + w1 + 1.2, y), (x2 - 1.2, y),
            arrowstyle="-|>", mutation_scale=11,
            linewidth=0.9, color=color, shrinkA=0, shrinkB=0,
        ))

    main_y, main_h = 44, 17
    b_h = box(3, main_y, 25, main_h, "编码表征", r"$h$", title_fs=10.2, formula_fs=10.0)
    b_z = box(34, main_y, 27, main_h, "变分采样", r"$z=\mu+\sigma\odot\varepsilon$", title_fs=10.2, formula_fs=9.3)
    b_f = box(67, main_y, 36, main_h, "FiLM 调制", r"$z'=z\odot(1+\gamma)+\delta$", title_fs=10.2, formula_fs=9.3)
    b_d = box(109, main_y, 23, main_h, "解码重构", r"$\hat{X}$", title_fs=10.2, formula_fs=10.0)
    for a, b in ((b_h, b_z), (b_z, b_f), (b_f, b_d)):
        right_arrow(a, b)

    cond_y, cond_h = 9, 15
    b_c = box(20, cond_y, 35, cond_h, "工况向量", r"$c\in\mathbb{R}^{d_c}$",
              edge=OCHRE, tint="#FBF6EF", title_fs=10.0, formula_fs=9.6)
    b_l = box(70, cond_y, 52, cond_h, "线性映射", r"$\gamma=W_\gamma c+b_\gamma,\ \delta=W_\delta c+b_\delta$",
              edge=OCHRE, tint="#FBF6EF", title_fs=10.0, formula_fs=8.8)
    right_arrow(b_c, b_l, OCHRE)

    ax.add_patch(FancyArrowPatch(
        (96, cond_y + cond_h + 1.2), (85, main_y - 1.2),
        arrowstyle="-|>", mutation_scale=11,
        linewidth=0.9, color=OCHRE, shrinkA=0, shrinkB=0,
    ))
    save(fig, "fig-film-structure", tight=False)


# ---------------------------------------------------------------- 图 5-3
def threshold_data():
    src = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\03_实验数据\sq_analysis_data.npz")
    z = np.load(src, allow_pickle=False)
    sc = z["test_scores_max"].astype(float)
    y = z["test_y"].astype(bool)
    val = z["val_scores_max"].astype(float)
    pcts = np.concatenate([np.arange(80, 100, 1.0), np.array([99.2, 99.5, 99.7, 99.9])])
    rows = []
    for p in pcts:
        thr = float(np.percentile(val, p))
        pred = sc > thr
        tp = int(np.sum(pred & y))
        fp = int(np.sum(pred & ~y))
        fn = int(np.sum(~pred & y))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + int(np.sum(~pred & ~y)), 1)
        rows.append((p, f1, rec, fpr))
    return np.asarray(rows), float(y.mean())


def draw_threshold_tradeoff():
    a, prevalence = threshold_data()
    pd.DataFrame(a, columns=["percentile", "f1", "recall", "fpr"]).to_csv(
        OUT / "threshold_tradeoff_data.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(135 * MM, 64 * MM),
                             gridspec_kw={"width_ratios": [1.08, 1.0]},
                             constrained_layout=True)
    ax = axes[0]
    ax.plot(a[:, 0], a[:, 2], color=INK, lw=1.1, label="召回率")
    ax.plot(a[:, 0], a[:, 1], color=TEAL, lw=1.4, label=r"$F_1$")
    ax.plot(a[:, 0], a[:, 3], color=OCHRE, lw=1.1, ls="--", label="误报率")
    i99 = int(np.argmin(np.abs(a[:, 0] - 99)))
    ax.axvline(99, color=GREY, lw=0.8, ls="-.")
    ax.text(98.8, 0.04, "P99", ha="right", va="bottom", fontsize=8, color=GREY)
    for k, color in ((1, TEAL), (2, INK), (3, OCHRE)):
        ax.plot(99, a[i99, k], "o", ms=4.2, mfc="white", mec=color, mew=0.9, zorder=5)
    ax.set_xlim(79.5, 100.4)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("阈值分位 / %")
    ax.set_ylabel("指标值")
    ax.set_title("(a) 阈值分位—指标曲线", loc="left")
    ax.legend(loc="lower left", ncol=1, handlelength=1.8, labelspacing=0.35)
    clean_axes(ax)

    ax = axes[1]
    grid_r = np.linspace(0.01, 1, 240)
    grid_f = np.linspace(0, 0.8, 240)
    r, f = np.meshgrid(grid_r, grid_f)
    tp = r * prevalence
    fn = (1 - r) * prevalence
    fp = f * (1 - prevalence)
    f1g = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    cs = ax.contour(f, r, f1g, levels=[0.4, 0.6, 0.7, 0.8, 0.85],
                    colors=["#B8BCBD"], linewidths=0.5)
    ax.plot([], [], color="#B8BCBD", lw=0.6, label=r"等 $F_1$ 线")
    cmap = LinearSegmentedColormap.from_list("teal_seq", ["#DCE8E4", "#7EA69E", TEAL])
    sm = ax.scatter(a[:, 3], a[:, 2], c=a[:, 0], cmap=cmap, s=16,
                    edgecolor="none", zorder=3)
    ax.plot(a[i99, 3], a[i99, 2], "o", ms=6.0, mfc="none", mec=RED, mew=1.1, zorder=4)
    ax.annotate(
        "P99", xy=(a[i99, 3], a[i99, 2]), xytext=(18, -14),
        textcoords="offset points", fontsize=8, color=RED,
        ha="left", va="top",
        arrowprops={"arrowstyle": "-", "color": RED, "lw": 0.7,
                    "shrinkA": 2, "shrinkB": 4,
                    "connectionstyle": "arc3,rad=-0.12"},
        zorder=5,
    )
    ax.set_xlim(0, 0.75)
    ax.set_ylim(0.35, 1.02)
    ax.set_xlabel("误报率")
    ax.set_ylabel("召回率")
    ax.set_title("(b) 召回率—误报率", loc="left")
    ax.legend(loc="lower right")
    clean_axes(ax, axis="both")
    cb = fig.colorbar(sm, ax=ax, pad=0.025, aspect=26)
    cb.set_label("阈值分位 / %", fontsize=8.3)
    cb.set_ticks([80, 85, 90, 95, 99])
    cb.set_ticklabels(["80", "85", "90", "95", "99"])
    cb.ax.tick_params(labelsize=7.4, length=2)
    cb.outline.set_visible(False)
    save(fig, "fig-threshold-tradeoff", tight=False)


# ---------------------------------------------------------------- 图 5-4
def draw_c12_arch():
    labels = ["self", "next", "next_ps", "D臂"]
    auc = np.array([0.9812, 0.9818, 0.9878, 0.9831])
    auc_sd = np.array([0.0033, 0.0036, 0.0002, 0.0032])
    fpr = np.array([0.0759, 0.0808, 0.2281, 0.0998])
    fpr_sd = np.array([0.0129, 0.0105, 0.0283, 0.0246])
    colors = [SLATE, OCHRE, RED, TEAL]
    y = np.arange(4)[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(135 * MM, 55 * MM), sharey=True,
                             constrained_layout=True)
    for ax, vals, errs, title, xlabel, xlim, step in (
        (axes[0], auc, auc_sd, "(a) AUC(late)", "AUC(late)", (0.974, 0.993), 0.0008),
        (axes[1], fpr, fpr_sd, "(b) 正常误报率", "正常误报率", (0, 0.29), 0.007),
    ):
        for yi, v, e, color in zip(y, vals, errs, colors):
            ax.errorbar(v, yi, xerr=e, fmt="o", ms=5.4, mfc=color, mec="white", mew=0.7,
                        ecolor=color, elinewidth=1.2, capsize=3, capthick=1.0, zorder=3)
            ax.text(v + e + step, yi, f"{v:.4f}", va="center", ha="left", fontsize=8.0)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.65, 3.65)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
        if xlabel == "AUC(late)":
            ax.set_xticks([0.975, 0.980, 0.985, 0.990])
            ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
        clean_axes(ax, axis="x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    save(fig, "fig-c12-arch", tight=False)


# ---------------------------------------------------------------- 图 5-5
def draw_film_gain():
    rows = [
        ("N-CMAPSS DS02", 0.0445, 0.0115, OCHRE),
        ("N-CMAPSS DS04", 0.0642, 0.0120, TEAL),
        ("N-CMAPSS DS07", 0.0666, 0.0122, TEAL),
        ("FDI-DS04", 0.0159, 0.0076, SLATE),
    ]
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(135 * MM, 55 * MM), constrained_layout=True)
    ax.axvline(0, color="#B8BCBD", lw=0.8)
    for yi, (name, mean, sd, color) in zip(y, rows):
        ax.errorbar(mean, yi, xerr=sd, fmt="D", ms=5.4, mfc=color, mec="white", mew=0.7,
                    ecolor=color, elinewidth=1.25, capsize=3.2, capthick=1.0, zorder=3)
        ax.text(0.083, yi, f"+{mean:.4f}", va="center", ha="left", fontsize=8.3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.7, 3.7)
    ax.set_xlim(0, 0.096)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel("综合得分增益（D−A）")
    clean_axes(ax, axis="x")
    save(fig, "fig-film-gain", tight=False)


# ---------------------------------------------------------------- 图 5-6
def draw_dynamic_response():
    work = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace")
    data = Path(r"D:\Development\paper\data\main")
    mgt_summary = pd.read_csv(work / "mgt_model_comparison/metrics_summary.csv")
    ind_summary = pd.read_csv(work / "independent_dynamic/metrics_summary.csv")
    mgt = pd.read_csv(data / "UCI_MGT_EE_微燃机电能预测/test/ex_4.csv")
    ind = pd.read_excel(data / "Independent_GasTurbine_5.68MW_2017H2/Revised_Data_Turbine.xlsx",
                        sheet_name="Filtered")
    ind = ind[(ind["Gas fuel flow"] > 0) & (ind["Real power"] > 0)].reset_index(drop=True)

    fig = plt.figure(figsize=(135 * MM, 112 * MM))
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.91, bottom=0.085, top=0.95,
                          wspace=0.52, hspace=0.48)

    ax = fig.add_subplot(gs[0, 0])
    t = mgt.time.to_numpy() / 3600
    ax.plot(t, mgt.input_voltage, color=TEAL, lw=0.9)
    ax.set_xlabel("时间 / h")
    ax.set_ylabel("输入电压 / V", color=TEAL)
    ax.tick_params(axis="y", colors=TEAL)
    ax.spines["left"].set_color(TEAL)
    ax2 = ax.twinx()
    ax2.plot(t, mgt.el_power, color=OCHRE, lw=0.75, alpha=0.9)
    ax2.set_ylabel("")
    ax2.set_title("电功率 / W", loc="right", fontsize=8.0, color=OCHRE, pad=3)
    ax2.tick_params(axis="y", colors=OCHRE)
    ax2.spines["right"].set_color(OCHRE)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(a) UCI-MGT", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(len(ind))
    for col, color, label in (
        ("Real power", TEAL, "功率"),
        ("Turbine temperature T5 #1", OCHRE, "温度 T5 #1"),
    ):
        values = ind[col].to_numpy(dtype=float)
        values = (values - values.mean()) / max(values.std(), 1e-12)
        ax.plot(x, values, color=color, lw=0.5, label=label)
    ax.set_xlabel("样本序号")
    ax.set_ylabel("标准化值")
    ax.set_title("(b) Independent：功率与温度", loc="left")
    ax.legend(loc="upper right", ncol=2, fontsize=7.5, frameon=True,
              framealpha=0.95, edgecolor="none")
    clean_axes(ax)

    ax = fig.add_subplot(gs[1, 0])
    models = ["arx", "narx", "kalman"]
    labels = ["ARX", "NARX", "状态空间"]
    values = [float(mgt_summary.loc[mgt_summary.model == m, "auc_median"].iloc[0]) for m in models]
    bars = ax.bar(labels, values, color=[TEAL, SLATE, GREY], width=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.2)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("中位 AUC")
    ax.set_title("(c) UCI-MGT：模型对照", loc="left")
    clean_axes(ax)

    ax = fig.add_subplot(gs[1, 1])
    order = ["Real power", "Turbine temperature T5 #1", "Turbine Exhaust temperature T7 (Average)"]
    labels = ["功率", "T5 #1", "T7"]
    values = [float(ind_summary.loc[ind_summary.target == t, "auc_median"].iloc[0]) for t in order]
    bars = ax.bar(labels, values, color=[TEAL, SLATE, GREY], width=0.55)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8.2)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("中位 AUC")
    ax.set_title("(d) Independent：异常对照", loc="left")
    clean_axes(ax)

    save(fig, "fig-dynamic-response-validation", tight=False)


if __name__ == "__main__":
    draw_film_structure()
    draw_threshold_tradeoff()
    draw_c12_arch()
    draw_film_gain()
    draw_dynamic_response()
    manifest = {
        "figures": ["fig-film-structure", "fig-threshold-tradeoff", "fig-c12-arch",
                    "fig-film-gain", "fig-dynamic-response-validation"],
        "note": "解释性文字移至正文/图注；数值口径未改。",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
