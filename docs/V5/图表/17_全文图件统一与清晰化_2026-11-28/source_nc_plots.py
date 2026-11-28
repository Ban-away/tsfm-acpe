"""N-CMAPSS 原始数据重绘：nc01 飞行包线与航段结构 / nc02 退化与故障注入
数据来源：DS01-005.h5、DS02-006.h5 实读；聚合量见 nc_agg.npz
"""
import os
import numpy as np
import h5py
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)

D = r"D:\Development\paper\data\main\N-CMAPSS\data_set"
WORK = r"D:\Development\paper\data\main\N-CMAPSS\data_set\redesign"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)

MM = 1 / 25.4
PAPER = "#ffffff"
INK = "#22262a"
TEAL = "#1f4b52"
OCHRE = "#a8763e"
SLATE = "#5b7a8c"
GREY = "#9aa0a6"
RED = "#a8382c"
EDGE = "#cfccc2"
SUB = "#6b6f68"

SEQ_TEAL = LinearSegmentedColormap.from_list("seq_teal", [
    "#f0f3f1", "#e8efec", "#c3d6d0", "#93b3ab", "#5c8781", "#2c5654", "#152726"])
UNIT_COLORS = ["#1f4b52", "#2c5654", "#5c8781", "#93b3ab", "#a8763e", "#8a5c2b"]
FC_COLORS = ["#1f4b52", "#5c8781", "#a8763e"]
FC_COLORS = ["#1f4b52", "#5b7a8c", "#a8763e"]


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "axes.unicode_minus": False,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "legend.frameon": False,
        "grid.color": "#e4e0d6",
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def despine(ax, left=True, bottom=True):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
    if not bottom:
        ax.spines["bottom"].set_visible(False)


def tag(ax, s, pad=5):
    ax.text(0.0, 1.02, s, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=mpl.rcParams["font.size"] + 0.3, color=INK)


def save(fig, name):
    stem = os.path.splitext(name)[0]
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=320, bbox_inches="tight",
                    pad_inches=0.04, facecolor=PAPER)
    print("saved", name, "%.0f KB" % (os.path.getsize(os.path.join(OUT, name)) / 1024))


def load_agg(sub):
    z = np.load(os.path.join(WORK, "nc_agg.npz"))
    return dict(unit=z[f"{sub}__unit"], cycle=z[f"{sub}__cycle"],
                rul=z[f"{sub}__rul"], cnt=z[f"{sub}__cnt"],
                XS=z[f"{sub}__XS"], TT=z[f"{sub}__TT"], WW=z[f"{sub}__WW"],
                xs=[str(x) for x in z[f"{sub}__xs_names"]],
                tn=[str(x) for x in z[f"{sub}__t_names"]],
                wn=[str(x) for x in z[f"{sub}__w_names"]])


def cycle_trace(fn, unit, cyc, step=4):
    p = os.path.join(D, fn)
    idx = []
    with h5py.File(p, "r") as f:
        n = f["A_dev"].shape[0]
        for i in range(0, n, 300000):
            a = f["A_dev"][i:i + 300000]
            pos = np.where((a[:, 0] == unit) & (a[:, 1] == cyc))[0]
            if len(pos):
                idx.append(i + pos)
        idx = np.concatenate(idx)
        W = f["W_dev"][idx[::step]]
    return W, len(idx)


# ---------------------------------------------------------------- nc01
def fig_nc01():
    ds1 = load_agg("DS01-005")

    W, nrows = cycle_trace("N-CMAPSS_DS01-005.h5", 2.0, 3.0)
    STEP = 4

    fig = plt.figure(figsize=(182 * MM, 120 * MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.22, 1], height_ratios=[1, 1],
                  left=0.075, right=0.960, top=0.862, bottom=0.165,
                  wspace=0.27, hspace=0.46)

    # (a) 飞行包线
    axa = fig.add_subplot(gs[0, 0])
    Ws = np.load(os.path.join(WORK, "W_sample__N-CMAPSS_DS01-005.npy"))
    hb = axa.hexbin(Ws[:, 1], Ws[:, 0] / 1000.0, gridsize=58, extent=(0, 0.78, 0, 36),
                    bins="log", cmap=SEQ_TEAL, mincnt=1, linewidths=0)
    axa.set_xlabel("飞行马赫数 Mach")
    axa.set_ylabel("高度 alt / kft")
    axa.set_xlim(0, 0.78)
    axa.set_ylim(0, 36)
    despine(axa)
    tag(axa, "(a) 六台机组的飞行包线（196 266 点）", pad=4)

    cb = fig.colorbar(hb, ax=axa, fraction=0.035, pad=0.012)
    cb.ax.set_ylabel("")
    cb.ax.text(0.5, 1.01, "样本数（log）", transform=cb.ax.transAxes,
               ha="center", va="bottom", fontsize=mpl.rcParams["font.size"] - 1.6)
    cb.ax.tick_params(labelsize=mpl.rcParams["font.size"] - 2, length=1.6, width=0.4)
    cb.outline.set_linewidth(0)

    # (b) 单次航段
    axb = fig.add_subplot(gs[0, 1])
    t = np.arange(len(W)) * STEP
    alt = W[:, 0] / 1000.0
    axb.plot(t, alt, color=TEAL, lw=1.15, label="高度 alt / kft")
    axb.set_xlabel("航段内时刻 / s（1 Hz）")
    axb.set_ylabel("高度 alt / kft", color=TEAL)
    axb.tick_params(axis="y", colors=TEAL)
    axb.set_ylim(0, 37)
    despine(axb)

    axb2 = axb.twinx()
    axb2.plot(t, W[:, 1], color=OCHRE, lw=1.15, label="马赫数 Mach")
    axb2.set_ylabel("飞行马赫数 Mach", color=OCHRE)
    axb2.tick_params(axis="y", colors=OCHRE)
    axb2.set_ylim(0, 0.95)
    axb2.spines["top"].set_visible(False)
    axb2.spines["right"].set_linewidth(0.6)
    axb2.spines["right"].set_color(OCHRE)

    # 阶段标注（贴底，避免与图例冲突）
    tpk = t[np.argmax(alt)]
    tend = t[-1]
    axb.axvspan(0, tpk, color=TEAL, alpha=0.045, lw=0)
    axb.axvspan(tpk, tend, color=OCHRE, alpha=0.045, lw=0)
    axb.text(tpk * 0.36, 1.5, "爬升", fontsize=mpl.rcParams["font.size"] - 1.5,
             color=SUB, ha="center")
    axb.text(tpk + (tend - tpk) * 0.5, 1.5, "巡航／下降",
             fontsize=mpl.rcParams["font.size"] - 1.5, color=SUB, ha="center")
    h1, l1 = axb.get_legend_handles_labels()
    h2, l2 = axb2.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=mpl.rcParams["font.size"] - 2.4,
               handlelength=1.4, labelspacing=0.2, borderaxespad=0.5)
    tag(axb, "(b) 一个循环内的工况记录（机组#2 第 3 循环，%d 秒）" % nrows, pad=4)

    # (c) 高度分布
    axc = fig.add_subplot(gs[1, 0])
    axc.hist(Ws[:, 0] / 1000.0, bins=36, range=(0, 36), color=SLATE, alpha=0.55,
             lw=0.0)
    axc.set_xlabel("高度 alt / kft")
    axc.set_ylabel("样本数")
    axc.set_xlim(0, 36)
    despine(axc)
    tag(axc, "(c) 高度分布（1 kft 分箱）", pad=4)

    # (d) 寿命与规模
    axd = fig.add_subplot(gs[1, 1])
    units = np.unique(ds1["unit"])
    life = np.array([ds1["cycle"][ds1["unit"] == u].max() for u in units])
    rows = np.array([ds1["cnt"][ds1["unit"] == u].sum() for u in units])
    y = np.arange(len(units))
    axd.barh(y, life, height=0.52, color=TEAL, lw=0)
    for i, (L, R) in enumerate(zip(life, rows)):
        axd.text(L + 1.2, i, "%d 循环 ｜ %.2f M 样本" % (L, R / 1e6), va="center",
                 fontsize=mpl.rcParams["font.size"] - 1.8, color=INK)
    axd.set_yticks(y)
    axd.set_yticklabels(["#%d" % u for u in units])
    axd.set_xlim(0, 148)
    axd.set_xlabel("寿命长度 / 循环数")
    axd.set_ylim(-0.6, len(units) - 0.4)
    despine(axd, bottom=False)
    axd.tick_params(axis="y", length=0)
    tag(axd, "(d) 六台机组的寿命与样本量（共 %.1f M 样本）" % (rows.sum() / 1e6), pad=4)

    fig.text(0.012, 0.972, "N-CMAPSS 单机组数据画像：飞行条件决定信号形态",
             ha="left", va="top", fontsize=mpl.rcParams["font.size"] + 1.2, color=INK)
    fig.text(0.012, 0.028,
             "数据：N-CMAPSS_DS01-005.h5 实读（A 的机组/循环、W 工况、Y 剩余寿命）。"
             "包线为全量 4.91 M 样本中每 25 点抽 1 的 196 266 点的六边形分箱（58 列，格内为样本数），"
             "色标取 log10，空格为无样本；(c) 与 (a) 用同一抽样。",
             fontsize=mpl.rcParams["font.size"] - 2.3, color=SUB)
    save(fig, "nc01_飞行包线与航段.png")
    plt.close(fig)


# ---------------------------------------------------------------- nc02
def fig_nc02():
    d1 = load_agg("DS01-005")
    d2 = load_agg("DS02-006")

    fig = plt.figure(figsize=(182 * MM, 114 * MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.02, 1, 1.16], height_ratios=[1, 1],
                  left=0.075, right=0.968, top=0.855, bottom=0.185,
                  wspace=0.46, hspace=0.50)

    # (a) RUL 轨迹：以寿命进度为横轴
    axa = fig.add_subplot(gs[:, 0])
    units = np.unique(d1["unit"])
    for i, u in enumerate(units):
        m = d1["unit"] == u
        cyc = d1["cycle"][m]
        rul = d1["rul"][m]
        o = np.argsort(cyc)
        axa.plot(cyc[o], rul[o], color=UNIT_COLORS[i], lw=1.1, alpha=0.95,
                 label="#%d（%d 循环）" % (u, int(cyc.max())))
        axa.plot([cyc.max()], [rul[o][-1]], "o", ms=2.8, mfc=PAPER,
                 mec=UNIT_COLORS[i], mew=0.9)
    axa.set_xlabel("循环数 cycle")
    axa.set_ylabel("剩余寿命 RUL / 循环")
    axa.set_xlim(0, 104)
    axa.set_ylim(-3, 108)
    despine(axa)
    axa.legend(loc="upper right", ncol=1, fontsize=mpl.rcParams["font.size"] - 2.4,
               handlelength=1.2, labelspacing=0.22, borderaxespad=0.4,
               columnspacing=0.9, handletextpad=0.5)
    tag(axa, "(a) 六台机组的退化轨迹", pad=4)

    # (b) 故障注入通道：DS01 仅 HPT 效率，DS02 为 HPT+LPT 复合
    axb = fig.add_subplot(gs[0, 1])
    for sub, d, ls in [("s01", d1, "-"), ("s02", d2, "--")]:
        tn = d["tn"]
        tt = d["TT"]
        for j, nm in enumerate(tn):
            if np.abs(tt[:, j]).max() < 1e-8:
                continue
            m = d["unit"] == np.unique(d["unit"])[0]
            cyc = d["cycle"][m]
            o = np.argsort(cyc)
            axb.plot(cyc[o], tt[m][o, j], ls=ls, lw=0.9,
                     color=TEAL if "HPT" in nm else OCHRE,
                     label="%s · %s" % (sub, nm.replace("_mod", "")))
    axb.set_xlabel("循环数 cycle")
    axb.set_ylabel("健康参数修正量")
    axb.axhline(0, color=GREY, lw=0.5)
    axb.set_xlim(0, 100)
    axb.set_ylim(-0.0205, 0.0012)
    despine(axb)
    axb.legend(loc="lower left", fontsize=mpl.rcParams["font.size"] - 2.4,
               handlelength=1.5, labelspacing=0.22, borderaxespad=0.5)
    tag(axb, "(b) 被改写的退化通道（首台机组）", pad=4)

    # (c) 10 个健康参数 × 2 子集的峰值幅度（矩阵）
    axc = fig.add_subplot(gs[0, 2])
    tn = d1["tn"]
    M = np.zeros((2, len(tn)))
    for i, d in enumerate([d1, d2]):
        M[i] = np.abs(d["TT"]).max(axis=0)
    Mm = (M * 1000).T                     # 10 x 2
    masked = np.ma.masked_where(Mm <= 0, Mm)
    cm = SEQ_TEAL.copy()
    cm.set_bad(PAPER)
    imc = axc.imshow(masked, aspect="auto", cmap=cm, vmin=0, vmax=Mm.max() * 1.05)
    axc.set_xticks([0, 1])
    axc.set_xticklabels(["s01", "s02"], fontsize=mpl.rcParams["font.size"] - 1.4)
    axc.set_yticks(np.arange(len(tn)))
    axc.set_yticklabels([t.replace("_mod", "") for t in tn],
                        fontsize=mpl.rcParams["font.size"] - 2.6)
    for r in range(Mm.shape[0]):
        for c in range(2):
            v = Mm[r, c]
            if v <= 0:
                axc.text(c, r, "—", ha="center", va="center",
                         fontsize=mpl.rcParams["font.size"] - 2.4, color="#b9b6ac")
            else:
                axc.text(c, r, "%.0f" % v, ha="center", va="center",
                         fontsize=mpl.rcParams["font.size"] - 2.2,
                         color="#ffffff" if v > 0.55 * Mm.max() else INK)
    axc.tick_params(axis="y", length=0)
    axc.tick_params(axis="x", length=0)
    for sp in axc.spines.values():
        sp.set_visible(False)
    axc.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    axc.set_yticks(np.arange(-0.5, len(tn), 1), minor=True)
    axc.grid(which="minor", color=EDGE, lw=0.5)
    axc.tick_params(which="minor", length=0)
    tag(axc, "(c) 峰值幅度 ×10³（— 为未改写）", pad=4)

    # (d) 退化起点：每台机 |HPT_eff| 超过阈值的最早循环
    axd = fig.add_subplot(gs[1, 1:])
    j = tn.index("HPT_eff_mod")
    for i, u in enumerate(units):
        m = d1["unit"] == u
        cyc = d1["cycle"][m]
        tt = d1["TT"][m, j]
        o = np.argsort(cyc)
        cyc, tt = cyc[o], tt[o]
        thr = 0.35 * np.abs(tt).max()
        onset = cyc[np.argmax(np.abs(tt) > thr)] if np.any(np.abs(tt) > thr) else np.nan
        axd.plot(cyc, np.abs(tt) * 1000, color=UNIT_COLORS[i], lw=1.05, alpha=0.9)
        i_on = np.argmax(np.abs(tt) > thr)
        y_on = np.abs(tt[i_on]) * 1000
        axd.plot([onset], [y_on], "o", ms=3.6, mfc=PAPER, mec=UNIT_COLORS[i], mew=0.9)
    axd.set_xlabel("循环数 cycle")
    axd.set_ylabel("|HPT 效率修正| ×10³")
    axd.set_xlim(0, 104)
    despine(axd)
    tag(axd, "(d) 六台机组的退化起点（颜色同 (a)；空心点 = |修正量| 首次达峰值的 35%）", pad=4)

    fig.text(0.012, 0.972, "退化结构与故障注入：不同子集改写不同的健康参数",
             ha="left", va="top", fontsize=mpl.rcParams["font.size"] + 1.2, color=INK)
    fig.text(0.012, 0.030,
             "数据：DS01-005 / DS02-006 的 T（10 个健康参数修正量）与 Y（剩余寿命），按 (机组, 循环) 聚合；"
             "s02 的机组编号沿用官方的 u=2,5,10,16,18,20。(b) 为各子集首台机组，(d) 为 DS01 全部六台；"
             "(c) 格内为 |修正量| 峰值 ×10³。",
             fontsize=mpl.rcParams["font.size"] - 2.3, color=SUB)
    save(fig, "nc02_退化与故障注入.png")
    plt.close(fig)


def fig_nc03():
    """工况主导度：R² / 退化偏移占全域跨度的比例 / T50 分布对比"""
    z = np.load(os.path.join(WORK, "nc_cruise.npz"), allow_pickle=True)
    names = [str(x) for x in z["names"]]
    r2 = z["r2"]
    frac = z["frac"] * 100.0
    rel = z["rel"] * 100.0
    t_e = z["t50_early"]; t_l = z["t50_late"]
    ne = int(z["n_early"]); nl = int(z["n_late"])
    rng_all = z["rng"]
    j50 = names.index("T50")

    order = np.argsort(r2)
    y = np.arange(len(names))

    fig = plt.figure(figsize=(182 * MM, 124 * MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1], height_ratios=[1.18, 1],
                  left=0.092, right=0.962, top=0.858, bottom=0.150,
                  wspace=0.09, hspace=0.48)

    axa = fig.add_subplot(gs[0, 0])
    axa.barh(y, r2[order], color=TEAL, lw=0, height=0.6)
    for i, k in enumerate(order):
        axa.text(r2[k] + 0.0012, i, "%.3f" % r2[k], va="center", ha="left",
                 fontsize=mpl.rcParams["font.size"] - 2.6, color=SUB)
    axa.set_yticks(y)
    axa.set_yticklabels([names[k] for k in order],
                        fontsize=mpl.rcParams["font.size"] - 2.6)
    axa.set_xlim(0.965, 1.006)
    axa.set_ylim(-0.7, len(names) - 0.3)
    axa.set_xlabel("由工况解释的方差占比")
    axa.tick_params(axis="y", length=0)
    despine(axa)
    tag(axa, "(a) 线性工况模型对 14 个传感器的解释力", pad=4)

    axb = fig.add_subplot(gs[0, 1], sharey=axa)
    axb.barh(y, frac[order], color=OCHRE, lw=0, height=0.6)
    for i, k in enumerate(order):
        axb.text(frac[k] + 0.06, i, "%.2f%%" % frac[k], va="center", ha="left",
                 fontsize=mpl.rcParams["font.size"] - 2.6, color=SUB)
    axb.set_xlim(0, 4.4)
    axb.set_xlabel("退化偏移 ÷ 通道全域跨度")
    axb.set_xticks([0, 1, 2, 3, 4])
    axb.tick_params(axis="y", length=0, labelleft=False)
    despine(axb, left=False)
    tag(axb, "(b) 退化偏移相对工况跨度的大小", pad=4)

    axc = fig.add_subplot(gs[1, :])
    bins = np.linspace(1035, 1100, 66)
    axc.hist(t_e, bins=bins, density=True, histtype="stepfilled", color=TEAL, lw=0,
             alpha=0.22, label="_nolegend_")
    axc.hist(t_l, bins=bins, density=True, histtype="stepfilled", color=OCHRE, lw=0,
             alpha=0.22, label="_nolegend_")
    axc.hist(t_e, bins=bins, density=True, histtype="step", color=TEAL, lw=0.9,
             label="寿命早期 RUL ≥ 80（%d 点）" % ne)
    axc.hist(t_l, bins=bins, density=True, histtype="step", color=OCHRE, lw=0.9,
             ls="--", label="寿命末期 RUL ≤ 20（%d 点）" % nl)
    axc.axvline(t_e.mean(), color=TEAL, lw=0.7, ls=":", ymax=0.62)
    axc.axvline(t_l.mean(), color=OCHRE, lw=0.7, ls=":", ymax=0.62)
    yv = 0.0452
    axc.annotate("", xy=(t_l.mean(), yv), xytext=(t_e.mean(), yv),
                 arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.6,
                                 shrinkA=0, shrinkB=0, mutation_scale=5))
    axc.text(0.5 * (t_e.mean() + t_l.mean()), yv + 0.0012,
             "Δ = %.1f K（%+.2f%%）" % (t_l.mean() - t_e.mean(), rel[j50]),
             ha="center", va="bottom", fontsize=mpl.rcParams["font.size"] - 1.8,
             color=INK)
    axc.set_xlabel("压气机出口温度 T50 / R（同一巡航工况：alt 29–31 kft、Mach 0.68–0.72）")
    axc.set_ylabel("概率密度")
    axc.set_xlim(1035, 1100)
    axc.set_ylim(0, 0.056)
    axc.legend(loc="upper right", fontsize=mpl.rcParams["font.size"] - 2.0,
               handlelength=1.5, labelspacing=0.22)
    despine(axc)
    tag(axc, "(c) 窗口内 T50 分布：统计上整体右移，但两组自身都宽于位移", pad=4)

    fig.text(0.012, 0.972, "N-CMAPSS 的传感器信号几乎由工况决定：退化只是叠加其上的小量",
             ha="left", va="top", fontsize=mpl.rcParams["font.size"] + 1.2, color=INK)
    fig.text(0.012, 0.030,
             "数据：N-CMAPSS_DS01-005.h5 全量 4 906 636 行。(a) 以 [1, alt, Mach, TRA, T2] 对每个传感器作最小二乘回归，"
             "纵轴为 R²（横轴自 0.965 起，仅为分辨差异）；(b) 在巡航窗口内取 RUL≥80 与 RUL≤20 两组样本的均值差，"
             "除以该通道全域跨度（P0–P100）；(c) 同一窗口内 T50 的样本级分布。",
             fontsize=mpl.rcParams["font.size"] - 2.3, color=SUB)
    save(fig, "nc03_工况主导度.png")
    plt.close(fig)


def fig_nc04():
    """飞行类别 Fc：把航段分成三档"""
    z = np.load(os.path.join(WORK, "nc_fc.npz"))
    Ws = z["Ws"]; fcs = z["fcs"]; fc_n = z["fc_n"]; fc_mean = z["fc_mean"]
    multi = int(z["multi"])

    fig = plt.figure(figsize=(182 * MM, 120 * MM))
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.12, 1],
                  left=0.062, right=0.972, top=0.874, bottom=0.152,
                  wspace=0.34, hspace=0.44)

    axs = []
    hbs = []
    vmax = None
    for k in range(3):
        axk = fig.add_subplot(gs[0, 2 * k:2 * k + 2], sharey=axs[0] if axs else None)
        m = fcs == (k + 1)
        hb = axk.hexbin(Ws[m, 1], Ws[m, 0] / 1000.0, gridsize=32,
                        extent=(0, 0.78, 0, 36), bins="log", cmap=SEQ_TEAL,
                        mincnt=1, linewidths=0)
        vmax = hb.get_clim()[1] if vmax is None else max(vmax, hb.get_clim()[1])
        axs.append(axk); hbs.append(hb)
        axk.set_xlim(0, 0.78); axk.set_ylim(0, 36)
        axk.set_xlabel("马赫数 Mach")
        axk.axhline(fc_mean[k, 0] / 1000.0, color=OCHRE, lw=0.6, ls=(0, (4, 3), ),
                    zorder=3)
        axk.text(0.03, fc_mean[k, 0] / 1000.0 + 0.5, "均值 %.1f kft" % (fc_mean[k, 0] / 1000),
                 transform=axk.get_yaxis_transform(), ha="left", va="bottom",
                 fontsize=mpl.rcParams["font.size"] - 2.2, color=OCHRE)
        despine(axk)
        if k:
            axk.tick_params(labelleft=False)
        tag(axk, "(a%s) Fc=%d｜%.1f 万点" % ("₁₂₃"[k], k + 1, fc_n[k] / 1e4), pad=4)
    for hb in hbs:
        hb.set_clim(1, vmax)
    axs[0].set_ylabel("高度 alt / kft")

    cb = fig.colorbar(hbs[-1], ax=axs[-1], fraction=0.048, pad=0.02)
    cb.set_label("样本数（log）", fontsize=mpl.rcParams["font.size"] - 1.8)
    cb.ax.tick_params(labelsize=mpl.rcParams["font.size"] - 2.2, length=1.4, width=0.4)
    cb.outline.set_linewidth(0)

    axb = fig.add_subplot(gs[1, 0:3])
    bins = np.linspace(0, 36, 37)
    for k in range(3):
        m = fcs == (k + 1)
        axb.hist(Ws[m, 0] / 1000.0, bins=bins, density=True, histtype="step",
                 color=FC_COLORS[k], lw=1.0,
                 label="Fc=%d（%d%%）" % (k + 1, round(fc_n[k] / fc_n.sum() * 100)))
    axb.set_xlabel("高度 alt / kft")
    axb.set_ylabel("概率密度")
    axb.set_xlim(0, 36)
    axb.legend(loc="upper right", fontsize=mpl.rcParams["font.size"] - 2.2,
               handlelength=1.4, labelspacing=0.2)
    despine(axb)
    tag(axb, "(b) 三类的高度分布：类别越高，航段被抬得越高", pad=4)

    axc = fig.add_subplot(gs[1, 3:6])
    data = [Ws[fcs == (k + 1), 2] for k in range(3)]
    bp = axc.boxplot(data, positions=[1, 2, 3], widths=0.42, patch_artist=True,
                     showfliers=False, medianprops=dict(color=PAPER, lw=1.0),
                     whiskerprops=dict(color=SUB, lw=0.6),
                     capprops=dict(color=SUB, lw=0.6),
                     boxprops=dict(lw=0.6))
    for i, p in enumerate(bp["boxes"]):
        p.set_facecolor(FC_COLORS[i]); p.set_alpha(0.80); p.set_edgecolor(SUB)
    for i, d in enumerate(data):
        axc.text(i + 1, np.median(d) + 1.2, "%.1f" % np.median(d), ha="center",
                 va="bottom", fontsize=mpl.rcParams["font.size"] - 2.2, color=INK)
    axc.set_xticks([1, 2, 3])
    axc.set_xticklabels(["Fc=1", "Fc=2", "Fc=3"])
    axc.set_ylabel("油门角 TRA / %")
    axc.set_xlim(0.45, 3.55)
    despine(axc)
    tag(axc, "(c) 三类的油门水平（标中位数）", pad=4)

    fig.text(0.012, 0.962, "飞行类别 Fc 是航段级的高度档标签：三类各走一次起降，巡航上限逐级抬高",
             ha="left", va="top", fontsize=mpl.rcParams["font.size"] + 1.2, color=INK)
    fig.text(0.012, 0.030,
             "数据：DS01-005 的 A 第 3 列 Fc 与 W（全量 4 906 636 行）。553 个 (机组, 循环) 中，"
             "含多个 Fc 的有 %d 个——每条航段自始至终只有一个 Fc。三类占比 17.3%% / 35.3%% / 47.5%%，"
             "上排为同一抽样 196 266 点按 Fc 拆分，三格色标统一；橙色虚线为各类高度均值。"
             "(b) 的阶梯状分布对应按高度层执行的分段爬升。" % multi,
             fontsize=mpl.rcParams["font.size"] - 2.3, color=SUB)
    save(fig, "nc04_飞行类别结构.png")
    plt.close(fig)


def fig_nc05():
    """通道 × 工况 的相关矩阵 + 通道间的冗余结构"""
    z = np.load(os.path.join(WORK, "nc_corr.npz"), allow_pickle=True)
    R = z["R"]; C = z["C"]
    names = [str(x) for x in z["names"]]
    wl = ["alt", "Mach", "TRA", "T2"]

    div = LinearSegmentedColormap.from_list("div_teal_ochre", [
        "#1f4b52", "#5c8781", "#c3d6d0", "#ffffff", "#e8dcc8", "#c39a6a", "#a8763e"])

    fig = plt.figure(figsize=(182 * MM, 112 * MM))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 2.3],
                  left=0.070, right=0.930, top=0.855, bottom=0.135, wspace=0.26)

    axa = fig.add_subplot(gs[0, 0])
    axa.imshow(R, cmap=div, vmin=-0.45, vmax=1.0, aspect="auto")
    axa.set_xticks(range(4))
    axa.set_xticklabels(wl, fontsize=mpl.rcParams["font.size"] - 2.0)
    axa.set_yticks(range(len(names)))
    axa.set_yticklabels(names, fontsize=mpl.rcParams["font.size"] - 2.4)
    axa.tick_params(length=0)
    for i in range(len(names)):
        for j in range(4):
            v = R[i, j]
            axa.text(j, i, "%+.2f" % v, ha="center", va="center",
                     fontsize=mpl.rcParams["font.size"] - 2.8,
                     color="#ffffff" if abs(v) > 0.55 else INK)
    for sp in axa.spines.values():
        sp.set_visible(False)
    axa.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    axa.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    axa.grid(which="minor", color=PAPER, lw=1.0, linestyle="-")
    axa.tick_params(which="minor", length=0)
    tag(axa, "(a) 通道与四个工况量", pad=4)

    axb = fig.add_subplot(gs[0, 1])
    mask = np.triu(np.ones_like(C), 1)
    Cm = np.ma.masked_where(mask == 1, C)
    cm = div.copy()
    cm.set_bad(PAPER)
    imb = axb.imshow(Cm, cmap=cm, vmin=-0.45, vmax=1.0, aspect="auto")
    axb.set_xticks(range(len(names)))
    axb.set_xticklabels(names, fontsize=mpl.rcParams["font.size"] - 2.8, rotation=90)
    axb.set_yticks(range(len(names)))
    axb.set_yticklabels(names, fontsize=mpl.rcParams["font.size"] - 2.4)
    axb.tick_params(length=0)
    for i in range(len(names)):
        for j in range(i):
            if abs(C[i, j]) >= 0.999:
                axb.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                            ec=RED, lw=1.7, zorder=5))
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.set_xticks(np.arange(-0.5, len(names), 1), minor=True)
    axb.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    axb.grid(which="minor", color=PAPER, lw=0.8, linestyle="-")
    axb.tick_params(which="minor", length=0)
    tag(axb, "(b) 通道两两相关（红框 = r ≥ 0.999）", pad=4)

    cb = fig.colorbar(imb, ax=axb, fraction=0.045, pad=0.008)
    cb.set_label("Pearson r", fontsize=mpl.rcParams["font.size"] - 1.8)
    cb.ax.tick_params(labelsize=mpl.rcParams["font.size"] - 2.2, length=1.4, width=0.4)
    cb.outline.set_linewidth(0)

    fig.text(0.012, 0.972, "传感器之间高度共线：压力通道近乎互为重复，冗余远多于退化信息",
             ha="left", va="top", fontsize=mpl.rcParams["font.size"] + 1.2, color=INK)
    fig.text(0.012, 0.030,
             "数据：DS01-005 全量 4 906 636 行。(a) 通道与工况量的 Pearson r；(b) 通道两两之间（下三角）。"
             "三对通道 r ≥ 0.999（红框）：P15–P21 为 1.0000，Ps30–P40 为 0.99998，T30–Nc 为 0.99927；"
             "P2 与 T2 的 r 达 0.991、与 alt 达 −0.994。色标 −0.45 至 1.0，按实际取值范围取值。",
             fontsize=mpl.rcParams["font.size"] - 2.3, color=SUB)
    save(fig, "nc05_通道冗余结构.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_nc01()
    fig_nc02()
    fig_nc03()
    fig_nc04()
    fig_nc05()
