# -*- coding: utf-8 -*-
"""
专业绘图 — 学术配图规范（academic-figure-generator，方案 C Teal+Amber 变体）

规范来源：
  ...\\2-论文过程\\skills\\academic-figure-generator\\academic-figure-prompt\\SKILL.md
  采纳：白色主导（≥70%）、边框而非彩色填充、2-3 色克制、分区标签+细分割线、
        每模块必有子内容、维度/公式标注、灰度可读。
实现：matplotlib 原生矢量绘制（非 AI 生图），数值全部取自实验数据文件。
排版约束：卡片内只放纯中文（不含 $），公式用 mathtext 单独渲染。
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

WORK = os.path.dirname(os.path.abspath(__file__))
DATA = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据"

MM = 1 / 25.4
W_FIG = 182 * MM

TEAL = "#1f4b52"; OCHRE = "#a8763e"; SLATE = "#5b7a8c"; GREY = "#9aa0a6"
RED = "#a8382c"; EDGE = "#cfccc2"; SUB = "#6b6f68"; INK = "#22262a"
PAPER = "#ffffff"; TINT_TEAL = "#eef3f2"; TINT_OCHRE = "#faf3ea"; TINT_GREY = "#f4f3f0"

SEQ_TEAL = LinearSegmentedColormap.from_list(
    "seq_teal", ["#f4f7f6", "#e6eeec", "#c3d6d0", "#93b3ab", "#5c8781", "#2c5654", "#152726"])
SEQ_OCHRE = LinearSegmentedColormap.from_list(
    "seq_ochre", ["#fdfaf5", "#f8efe0", "#ecd6b2", "#d6b083", "#b3854f", "#8a5c2b"])
DIV_WARM = LinearSegmentedColormap.from_list(
    "div_warm", ["#2c5654", "#7c9d99", "#ffffff", "#d4ae7c", "#8a5c2b"])


def style(base=8.0):
    rcParams.update({
        "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 0.9, "ytick.labelsize": base - 0.9,
        "legend.fontsize": base - 1,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0,
        "grid.linewidth": 0.35, "grid.color": "#e2ded4",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.direction": "in", "ytick.direction": "in",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "legend.frameon": False, "legend.handlelength": 1.2,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "figure.dpi": 150, "savefig.dpi": 320,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
    })


def save(fig, name):
    fig.savefig(os.path.join(WORK, name), facecolor=PAPER)
    plt.close(fig)
    print("  ->", name)


LINE_GAP = 3.25


def h_for(n, formula=False, extra=0.0):
    return 4.2 + n * LINE_GAP + (4.6 if formula else 0.0) + extra


def card(ax, x, y, w, h, title, lines=(), formula=None, edge=EDGE, lw=0.75,
         tsize=7.3, lsize=6.3, num=None, tint=None, tag=None, sub_lines=None):
    for s in lines:
        assert "$" not in s, "卡片内勿混排 LaTeX：" + s
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=%.3f" % (min(w, h) * 0.06),
                                facecolor=(tint or PAPER), edgecolor=edge, linewidth=lw, zorder=2))
    if num is not None:
        ax.text(x + w * 0.05, y + h - 0.9, num, fontsize=lsize + 0.6, color=edge,
                ha="left", va="top", zorder=3)
    ty = y + h - 1.6
    ax.text(x + w * 0.5, ty, title, fontsize=tsize, color=INK, ha="center", va="top", zorder=3)
    ly = ty - 3.3
    for s in lines:
        ax.text(x + w * 0.5, ly, s, fontsize=lsize, color=SUB, ha="center", va="top", zorder=3)
        ly -= LINE_GAP
    if formula:
        ax.text(x + w * 0.5, y + 2.3, formula, fontsize=lsize - 0.3, color=INK,
                ha="center", va="center", zorder=3)
    if tag:
        ax.text(x + w * 0.5, y - 0.6, tag, fontsize=5.8, color=GREY, ha="center", va="top", zorder=3)


def flow(ax, p1, p2, color=INK, lw=0.7, ls="-", rad=0.0, head=4.4):
    ax.add_patch(FancyArrowPatch(p1, p2,
                                 arrowstyle="-|>,head_length=%.1f,head_width=%.1f" % (head, head * 0.5),
                                 connectionstyle="arc3,rad=%.3f" % rad, linestyle=ls,
                                 color=color, linewidth=lw, zorder=4))
    if 0:
        pass


def layer_tag(ax, x0, x1, name, sub=None, y=100.0, color=TEAL, fs=7.1, subs=5.9):
    ax.text((x0 + x1) / 2, y, name, fontsize=fs, color=color, ha="center", va="bottom", zorder=5)
    if sub:
        ax.text((x0 + x1) / 2, y - 2.2, sub, fontsize=subs, color=GREY, ha="center", va="bottom", zorder=5)
    ax.plot([x0, x1], [y - 4.2, y - 4.2], color=EDGE, lw=0.6, zorder=1, solid_capstyle="butt")


# ============================================================
# p01  检测框架总体架构
# ============================================================
def fig_p01():
    fig = plt.figure(figsize=(W_FIG, 97 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 68); ax.axis("off")

    H = h_for(5, formula=True)          # ≈ 25
    Y0 = 31.0
    cols = [(1.5, 23.5), (25.5, 47.5), (49.5, 73.5), (75.5, 98.5)]
    for (x0, x1), nm, sb in zip(cols,
            ["INPUT ADAPTATION", "BACKBONE ENCODING", "CONDITIONAL RECONSTRUCTION", "DETECTION DECISION"],
            ["输入改造层", "骨干编码层", "条件化重构层", "检测决策层"]):
        layer_tag(ax, x0, x1, nm, sub=sb, y=65.5)

    x0, x1 = cols[0]
    card(ax, x0, Y0, x1 - x0, H, "窗口构造",
         ["输入：批 × 14 通道 × 60 时刻",
          "工况：批 × 4 维操作条件",
          "全局标准化，统计量取训练集",
          "恒等归一化替代 InstanceNorm",
          "水平漂移全程保留"],
         formula=r"$X\in\mathbb{R}^{B\times14\times W}$", edge=TEAL, lw=1.0, num="Ⅰ", tint="white")

    x0, x1 = cols[1]
    card(ax, x0, Y0, x1 - x0, H, "Chronos 时序编码器",
         ["14 通道 → 14 条独立序列",
          "同一样本共享分组标识",
          "全解冻微调：先验→任务适配",
          "平均池化得通道×维度表征",
          "编码器参数约 1.0 亿"],
         formula=r"$h\in\mathbb{R}^{B\times14\times D_M}$", edge=TEAL, lw=1.0, num="Ⅱ", tint="white")

    x0, x1 = cols[2]
    card(ax, x0, Y0, x1 - x0, H, "变分隐空间 + 工况调制",
         ["变分头：均值与对数方差",
          "重参数化采样，隐维度 64",
          "FiLM 逐维仿射调制",
          "工况不进入编码器上下文",
          "解码器重构同形状窗口"],
         formula=r"$z'=z\odot(1+\gamma)+\beta$", edge=TEAL, lw=1.0, num="Ⅲ", tint="white")

    x0, x1 = cols[3]
    card(ax, x0, Y0, x1 - x0, H, "分数与判定",
         ["逐元素平方重构误差",
          "通道时间均值后取最大",
          "阈值取健康验证窗 P99",
          "连续 3 窗越线确认告警",
          "告警窗减去标签起点"],
         formula=r"$s_{\max}={\max}_{c}\ \overline{s_{t,c}}$", edge=TEAL, lw=1.0, num="Ⅳ", tint="white")

    for i in range(3):
        flow(ax, (cols[i][1] + 0.2, Y0 + H * 0.5), (cols[i + 1][0] - 0.2, Y0 + H * 0.5))

    # 工况条件支路
    uy = Y0 + H + 2.0
    ax.plot([4.8, 4.8], [Y0 + H + 0.3, uy], color=OCHRE, lw=0.7, ls=(0, (2.4, 1.5)), zorder=4)
    ax.plot([4.8, 60.0], [uy, uy], color=OCHRE, lw=0.7, ls=(0, (2.4, 1.5)), zorder=4)
    flow(ax, (60.0, uy), (60.0, Y0 + H + 0.3), ls=(0, (2.4, 1.5)), color=OCHRE, lw=0.7)
    ax.text(5.4, uy + 0.4, "工况条件支路：4 维工况 → 64 维调制参数",
            fontsize=6.1, color=OCHRE, ha="left", va="bottom", zorder=5)

    # 训练目标
    ax.add_patch(Rectangle((1.5, 27.4), 97.0, 0.5, facecolor=EDGE, edgecolor="none", zorder=1))
    ax.text(1.5, 23.6, "训练目标", fontsize=6.7, color=TEAL, ha="left", va="center", zorder=5)
    ax.text(13.6, 23.6,
            r"$\mathcal{L}=\mathrm{MAE}(X,\hat{X})+\beta\,\mathrm{KL}\left(q(z\,|\,X)\,\|\,p(z)\right),\ \ \beta=1\times10^{-3}$",
            fontsize=6.9, color=INK, ha="left", va="center", zorder=5)

    # 三特性
    feats = [("端到端可微", "输入标准化 → 重构误差全链路可微，\n训练目标直接作用于判据"),
             ("逐窗在线", "推理每窗口独立完成，\n不依赖未来时刻数据"),
             ("健康数据即可训练", "仅需健康段与工况变量，\n阈值在健康验证集标定")]
    for i, (t, d) in enumerate(feats):
        xx = 1.5 + i * 32.6
        ax.plot([xx, xx + 30.5], [17.4, 17.4], color=EDGE, lw=0.5, zorder=1)
        ax.text(xx, 15.8, t, fontsize=6.5, color=TEAL, ha="left", va="top", zorder=5)
        ax.text(xx, 12.6, d, fontsize=6.0, color=SUB, ha="left", va="top", zorder=5, linespacing=1.7)

    ax.text(1.5, 3.2, "训练机组 2 / 5 / 10 / 16 / 18（仅健康段，循环 < 3，按 8:2 划分）　·　"
                      "测试机组 11 / 14 / 15 / 20（全运行段，不参与任何标定）",
            fontsize=6.1, color=GREY, ha="left", va="center", zorder=5)

    save(fig, "p01_检测框架总体架构.png")


# ============================================================
# p02  工况条件化调制（FiLM）
# ============================================================
def fig_p02():
    fig = plt.figure(figsize=(W_FIG, 104 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")

    layer_tag(ax, 1.5, 65.0, "CONDITIONAL PATH", sub="工况支路：由操作条件生成调制参数", y=73.5, color=OCHRE)

    Hb = h_for(2, formula=True)          # ≈ 14.2
    yb = 55.0
    card(ax, 1.5, yb, 19.5, Hb, "工况向量",
         ["4 维操作条件", "训练集统计标准化"],
         formula=r"$u\in\mathbb{R}^{4}$", edge=OCHRE, lw=0.9, num="①", tint=TINT_OCHRE)
    card(ax, 23.5, yb, 19.5, Hb, "两层线性嵌入",
         ["4 维 → 64 维", "与主模型联合训练"],
         formula=r"$\mathbb{R}^{4}\rightarrow\mathbb{R}^{64}$", edge=OCHRE, lw=0.9, num="②", tint=TINT_OCHRE)
    card(ax, 45.5, yb, 19.5, Hb, "调制参数",
         ["缩放与平移两支路", "与隐变量逐维对应"],
         formula=r"$\gamma,\ \beta\in\mathbb{R}^{64}$", edge=OCHRE, lw=0.9, num="③", tint=TINT_OCHRE)
    flow(ax, (21.2, yb + Hb * 0.5), (23.3, yb + Hb * 0.5))
    flow(ax, (43.2, yb + Hb * 0.5), (45.3, yb + Hb * 0.5))

    layer_tag(ax, 1.5, 65.0, "LATENT PATH", sub="隐变量支路：编码 → 变分 → 条件化重构", y=44.0, color=TEAL)

    yl = 25.5
    card(ax, 1.5, yl, 19.5, Hb, "编码表征",
         ["平均池化后"],
         formula=r"$h\in\mathbb{R}^{B\times(14\cdot D_M)}$", edge=TEAL, lw=0.9, num="Ⅰ")
    card(ax, 23.5, yl, 19.5, Hb, "变分头",
         ["输出均值与对数方差"],
         formula=r"$\mu,\ \log\sigma^{2}\in\mathbb{R}^{64}$", edge=TEAL, lw=0.9, num="Ⅱ")
    card(ax, 45.5, yl, 19.5, Hb, "重参数化",
         ["梯度可回传，与先验解耦"],
         formula=r"$z=\mu+\sigma\odot\varepsilon$", edge=TEAL, lw=0.9, num="Ⅲ")
    flow(ax, (21.2, yl + Hb * 0.5), (23.3, yl + Hb * 0.5))
    flow(ax, (43.2, yl + Hb * 0.5), (45.3, yl + Hb * 0.5))

    # 右侧：调制 + 重构（两输入汇合）
    big = FancyBboxPatch((68.5, 22.0), 30.0, 45.0,
                         boxstyle="round,pad=0,rounding_size=0.6",
                         facecolor=TINT_TEAL, edgecolor=TEAL, linewidth=1.1, zorder=2)
    ax.add_patch(big)
    ax.text(83.5, 64.6, "④  逐维仿射调制与重构", fontsize=7.2, color=INK, ha="center", va="top", zorder=3)
    ax.plot([70.0, 97.0], [61.6, 61.6], color=EDGE, lw=0.5, zorder=3)
    ax.text(83.5, 59.6, "缩放调节基准尺度，平移调节基准水平", fontsize=6.2, color=SUB,
            ha="center", va="top", zorder=3)
    ax.text(83.5, 56.3, "缩放取 1+γ，γ=0 时退化为恒等", fontsize=6.2, color=SUB,
            ha="center", va="top", zorder=3)
    ax.text(83.5, 51.8, r"$z'=z\odot(1+\gamma)+\beta$", fontsize=7.4, color=INK,
            ha="center", va="center", zorder=3)
    ax.plot([70.0, 97.0], [47.6, 47.6], color=EDGE, lw=0.5, zorder=3)
    ax.text(83.5, 45.4, "解码器重构原始窗口，与输入同形状", fontsize=6.2, color=SUB,
            ha="center", va="top", zorder=3)
    ax.text(83.5, 40.4, r"$\hat{X}=\mathrm{Dec}(z'),\ \ \hat{X}\in\mathbb{R}^{B\times14\times W}$",
            fontsize=7.2, color=INK, ha="center", va="center", zorder=3)
    ax.plot([70.0, 97.0], [35.4, 35.4], color=EDGE, lw=0.5, zorder=3)
    ax.text(83.5, 33.4, "两条输入：隐变量（下）与调制参数（上）", fontsize=6.0, color=GREY,
            ha="center", va="top", zorder=3)
    ax.text(83.5, 30.0, "输出与输入逐元素比对即得重构误差", fontsize=6.0, color=GREY,
            ha="center", va="top", zorder=3)

    flow(ax, (65.2, yb + 4.2), (72.0, 63.5), color=OCHRE, ls=(0, (2.4, 1.5)), rad=0.06, lw=0.75)
    flow(ax, (65.2, yl + Hb * 0.55), (72.0, 34.0), color=INK, rad=-0.04, lw=0.75)

    # 底部说明
    ax.add_patch(FancyBboxPatch((1.5, 1.6), 62.0, 15.0, boxstyle="round,pad=0,rounding_size=0.4",
                                facecolor=TINT_GREY, edgecolor=EDGE, lw=0.55, zorder=2))
    ax.text(3.2, 15.2, "为什么作用在隐空间，而不是输入侧或骨干表征", fontsize=6.5, color=TEAL,
            ha="left", va="top", zorder=3)
    ax.text(3.2, 11.8,
            "① 隐空间仅 64 维，调制网络只引入 O(L) 量级参数，不显著扩大模型容量；\n"
            "② 工况不进入时序编码器的上下文，避免污染通道动态模式的表征学习；\n"
            "③ 作用在重参数化之后，与变分正则解耦，不改变隐空间先验约束。",
            fontsize=6.1, color=SUB, ha="left", va="top", zorder=3, linespacing=1.75)

    ax.text(66.5, 14.0, "γ = 0 且 β = 0 时", fontsize=6.2, color=GREY, ha="left", va="top", zorder=3)
    ax.text(66.5, 11.2, "调制退化为恒等映射", fontsize=6.2, color=GREY, ha="left", va="top", zorder=3)
    ax.text(66.5, 8.4, "对应消融配置 noFiLM", fontsize=6.2, color=GREY, ha="left", va="top", zorder=3)

    save(fig, "p02_工况条件化调制结构.png")


# ============================================================
# p03  训练—标定—评测流程
# ============================================================
def fig_p03():
    fig = plt.figure(figsize=(W_FIG, 143 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 112); ax.axis("off")

    for x0, x1, nm, sb in [(1.5, 31.0, "STAGE 1 · TRAIN", "输入：原始健康段窗口"),
                           (34.0, 63.5, "STAGE 2 · CALIBRATE", "输入：阶段一输出的健康分数与重建"),
                           (66.5, 98.5, "STAGE 3 · EVALUATE", "输入：阶段二锁定的分数与阈值")]:
        layer_tag(ax, x0, x1, nm, sub=sb, y=108.0)

    H3 = h_for(3)            # ≈ 14
    ys = [88.8, 70.4, 52.0]

    card(ax, 1.5, ys[0], 29.5, H3, "数据组织",
         ["5 台训练机组健康段（循环 < 3）", "窗口 60 步、步长 60", "训练 1715 窗 / 验证 427 窗"],
         edge=TEAL, lw=0.9)
    card(ax, 1.5, ys[1], 29.5, H3, "前向计算",
         ["标准化 → 编码 → 变分", "→ 工况调制 → 解码重构", "仅健康样本参与，不引入异常标注"],
         edge=TEAL, lw=0.9)
    card(ax, 1.5, ys[2], 29.5, H3, "反向优化",
         ["重构误差 + 变分正则", "Adam、裁剪 1.0、300 轮", "单配置约 25 min、显存约 4 GB"],
         edge=TEAL, lw=0.9)
    flow(ax, (16.3, ys[0] - 0.3), (16.3, ys[1] + H3 + 0.3))
    flow(ax, (16.3, ys[1] - 0.3), (16.3, ys[2] + H3 + 0.3))

    card(ax, 34.0, ys[0], 29.5, H3, "分数类型选择",
         ["最大 / 均值 / 前三均值 / 后半均值", "四种排序一致性约 96%", "固定为最大分数（综合最优）"],
         edge=OCHRE, lw=0.9)
    card(ax, 34.0, ys[1], 29.5, H3, "阈值候选",
         ["P85 / P90 / P93 / P95 / P97 / P99", "基于 427 个健康窗的分数分位", "六档阈值全部在验证集上生成"],
         edge=OCHRE, lw=0.9)
    card(ax, 34.0, ys[2], 29.5, H3, "联合选择",
         ["六组候选中选出 P99（完整配置）", "五项指标等权合成（见下方公式）", "测试集全程不参与选择"],
         edge=OCHRE, lw=0.9)
    flow(ax, (48.7, ys[0] - 0.3), (48.7, ys[1] + H3 + 0.3))
    flow(ax, (48.7, ys[1] - 0.3), (48.7, ys[2] + H3 + 0.3))

    card(ax, 66.5, ys[0], 32.0, H3, "逐窗判定",
         ["分数与阈值比较 → 连续 k 窗确认", "k = 1 / 3 / 5，最终配置 k = 3", "k 越大误报越少、告警越滞后"],
         edge=RED, lw=1.0)
    card(ax, 66.5, ys[1], 32.0, H3, "五项指标",
         ["全段与后期 AUC、F1", "准确率、误报率", "与 13 个基线在同一协议下计算"],
         edge=RED, lw=0.9)
    card(ax, 66.5, ys[2], 32.0, H3, "检测延迟",
         ["告警窗减去标签起点", "4 台测试机组全部产生告警", "按机组记录告警与标签起点之差"],
         edge=RED, lw=0.9)
    flow(ax, (82.5, ys[0] - 0.3), (82.5, ys[1] + H3 + 0.3))
    flow(ax, (82.5, ys[1] - 0.3), (82.5, ys[2] + H3 + 0.3))

    # 公式带
    ax.add_patch(Rectangle((1.5, 47.0), 97.0, 0.5, facecolor=EDGE, edgecolor="none", zorder=1))
    ax.text(1.5, 43.2, "综合得分", fontsize=6.6, color=TEAL, ha="left", va="center", zorder=5)
    ax.text(15.0, 43.2,
            r"$\mathrm{Score}=\dfrac{\mathrm{AUC}_{\mathrm{late}}+\mathrm{AUC}_{\mathrm{full}}+\mathrm{F1}+acc+(1-\mathrm{FPR})}{5}$",
            fontsize=6.3, color=INK, ha="left", va="center", zorder=5)
    ax.text(55.0, 43.2, "五项等权（R 与 FNR 共线，已剔除）",
            fontsize=6.2, color=SUB, ha="left", va="center", zorder=5)

    # ---- 真实分数轨迹 ----
    z = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=True)
    vs, ts, ty, tu, tq = (z["val_scores_max"], z["test_scores_max"], z["test_y"],
                          z["test_units"], z["test_sq_sensor"])
    thr = float(np.percentile(vs, 99))

    axt = fig.add_axes([0.078, 0.026, 0.890, 0.278])
    m = tu == 11
    s = ts[m]; y = ty[m]
    xw = np.arange(len(s)) * 60 / 3600.0      # 小时
    onset = int(np.argmax(y))                  # 标签起点（test_y 首个真值）
    k = 121
    pad = k // 2
    sp = np.pad(s, pad, mode="edge")
    trend = np.array([np.median(sp[i:i + k]) for i in range(len(s))])

    axt.axvspan(xw[onset], xw[-1], color="#f4f2ec", zorder=0, lw=0)
    axt.plot(xw, s, color=TEAL, lw=0.24, alpha=0.22, zorder=2)
    axt.plot(xw, trend, color=TEAL, lw=1.25, zorder=3)
    axt.axhline(thr, color=RED, lw=0.85, ls=(0, (3.2, 1.6)), zorder=4)
    axt.text(xw[-1] * 1.002, thr * 1.3, r"$P_{99}$", color=RED, fontsize=6.2, ha="right", va="bottom")

    # 标签起点之后的首次 k=3 确认
    alarm = None
    run = 0
    for i in range(onset, len(s)):
        run = run + 1 if s[i] > thr else 0
        if run == 3:
            alarm = i - 2
            break
    if alarm is not None:
        axt.plot([xw[alarm]], [thr], "o", ms=3.6, mfc=RED, mec=RED, zorder=6)
        delta = (xw[alarm] - xw[onset])
        tag = ("Δ = %+.1f h" % delta)
        axt.annotate("首次 k=3 确认告警　%s" % tag,
                     xy=(xw[alarm], thr),
                     xytext=(xw[alarm] + xw[-1] * 0.035, 3e-2),
                     fontsize=6.1, color=RED, ha="left", va="bottom",
                     arrowprops=dict(arrowstyle="-", color=RED, lw=0.5, shrinkB=2))

    axt.axvline(xw[onset], color=SLATE, lw=0.75, ls=(0, (1.8, 1.8)), zorder=4)
    axt.text(xw[onset] + xw[-1] * 0.006, 6e-1, "标签起点",
             fontsize=6.1, color=SLATE, ha="left", va="top")
    fp_rate = float((s[:onset] > thr).sum() / onset)
    axt.text(xw[-1] * 0.985, 6e-1, "健康段越线比例 %.1f%%（构成误报）" % (fp_rate * 100),
             fontsize=6.1, color=GREY, ha="right", va="top")

    axt.set_yscale("log")
    axt.set_xlim(0, xw[-1])
    axt.set_ylim(2e-5, 3.0)
    axt.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    axt.yaxis.set_minor_formatter(NullFormatter())
    axt.set_xlabel("时间 / h（测试机组 #11，共 %d 个窗口，每窗 60 s）" % len(s), fontsize=6.8)
    axt.set_ylabel("窗口异常分数（对数轴）", fontsize=6.6)
    axt.tick_params(labelsize=6.0, which="both")
    axt.grid(True, which="major", axis="y", color="#eae7de", lw=0.35)
    axt.set_title("最终配置在测试机组 #11 上的逐窗分数轨迹：细线为原始分数，粗线为 121 窗滑动中位数",
                  loc="left", fontsize=6.6, color=INK, pad=5)

    save(fig, "p03_训练标定评测流程.png")


NAME_MAP = {
    "trad_z_score": "Z-score", "trad_iqr": "IQR",
    "trad_isolation_forest": "Isolation Forest", "trad_lof": "LOF",
    "trad_knn": "kNN", "trad_ocsvm": "OC-SVM", "trad_dbscan": "DBSCAN",
    "dl_LSTM-AE": "LSTM-AE", "dl_MLP-AE": "MLP-AE", "dl_CNN-AE": "CNN-AE",
    "dl_LSTM-VAE": "LSTM-VAE",
    "tsfm_Moirai_combo_mae_lr5e-3": "Moirai（时序基础模型）",
    "tsfm_MOMENT_combo_mae_lr5e-3": "MOMENT（时序基础模型）",
    "C0_seed42": "Chronos-FRD（9 seed 均值）",
}
METRIC_CN = {"composite": "综合得分", "f1": "F1", "auc_late": "后期 AUC",
             "acc": "准确率", "fpr": "误报率 FPR"}


def load_json(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


# ---- 综合得分：统一按方案 1.5 节定义的「5 项」口径 -------------------------------
# 方案（实验过程完整总结 §1.5）定义：
#   Score = (AUC_late + AUC_full + F1 + acc + (1 - FPR)) / 5
# 去掉召回率 R 与漏报率 FNR 的原因：两者 r = -1.000 完全共线，重复计入等于给同一维度双倍权重。
# 注意：部分结果文件的 composite 字段是旧的「8 项」口径（多计 prec/rec/fnr），本脚本一律现算 5 项。
_AE = {}


def _exp():
    if "d" not in _AE:
        _AE["d"] = load_json("all_experiment_data.json")
    return _AE["d"]


def c5(m):
    """5 项综合得分，m 为含 8 个原始指标的 best_metrics 字典。"""
    return (m["auc_late"] + m["auc_full"] + m["f1"] + m["acc"] + (1 - m["fpr"])) / 5


SEED_KEYS = ["42", "123", "456", "789", "2024", "999", "111", "314", "666"]


def seeds5():
    """9 个种子的 5 项综合得分（种子记录里的 composite 是 8 项旧口径，故现算）。"""
    sd = load_json("seed_results_9seeds.json")
    return np.array([c5(sd[k]) for k in SEED_KEYS]), sd


def base5():
    """13 个基线的 5 项综合得分。

    statistical_tests.json 的 baseline 列里，11 条传统/深度基线本就是 5 项（其 auc_full 为 0
    表示当时未落盘，但记录的 composite 由 5 项公式反解出的 auc_full 落在 (0,1) 内，故可信）；
    两个时序基础模型是按 8 项存的，改由其 best_metrics 现算 5 项。
    """
    st = load_json("statistical_tests.json")
    out = {k: v["composite"]["baseline"] for k, v in st.items() if k != "C0_seed42"}
    for k, nm in [("tsfm_Moirai_combo_mae_lr5e-3", "Moirai_combo_mae_lr5e-3"),
                  ("tsfm_MOMENT_combo_mae_lr5e-3", "MOMENT_combo_mae_lr5e-3")]:
        out[k] = c5(_exp()["tsfm_comparison_gpu0.json"][nm]["best_metrics"])
    return out


# ============================================================
# p04  与 13 个基线的综合得分对比
# ============================================================
def fig_p04():
    st = load_json("statistical_tests.json")
    bl = base5()
    rows = sorted(bl.items(), key=lambda t: t[1])
    seeds, sd = seeds5()
    c0m = float(seeds.mean())
    c0s = float(seeds.std(ddof=0))

    fig = plt.figure(figsize=(W_FIG, 92 * MM))
    ax = fig.add_axes([0.315, 0.155, 0.585, 0.705])

    ys = np.arange(len(rows))
    vals = [r[1] for r in rows]
    ax.axvspan(c0m - c0s * 1.96, c0m + c0s * 1.96, color=TINT_TEAL, zorder=0, lw=0)
    ax.axvline(c0m, color=TEAL, lw=0.8, ls=(0, (3.2, 1.8)), zorder=1)

    for i, (k, v) in enumerate(rows):
        if k.startswith("tsfm_Moirai"):
            ax.plot([v], [i], "o", ms=4.6, mfc="none", mec=OCHRE, mew=1.0, zorder=4)
        else:
            ax.plot([v], [i], "o", ms=3.9, mfc=SLATE, mec=SLATE, zorder=4)
        ax.text(v - 0.006, i, "%.3f" % v, fontsize=5.6, color=SUB, ha="right", va="center")

    # 本方法一行：9 个种子散点 + 均值与 1.96 倍标准差
    ytop = len(rows)
    jit = np.linspace(-0.19, 0.19, len(seeds))
    ax.plot(seeds, ytop + jit, "o", ms=3.2, mfc=TEAL, mec="none", alpha=0.62, zorder=4)
    ax.errorbar([c0m], [ytop], xerr=[[c0s * 1.96], [c0s * 1.96]], fmt="D", ms=4.6,
                mfc=TEAL, mec=TEAL, ecolor=TEAL, elinewidth=0.8, capsize=2.0,
                capthick=0.8, zorder=5)

    ax.set_yticks(np.arange(len(rows) + 1))
    ax.set_yticklabels([NAME_MAP[k] for k, _ in rows] + ["Chronos-FRD（9 个种子）"], fontsize=7.0)
    ax.tick_params(axis="y", pad=3)
    for lab in ax.get_yticklabels()[-1:]:
        lab.set_color(TEAL)
    ax.set_ylim(-0.75, len(rows) + 0.75)
    ax.set_xlim(0.46, 0.955)
    ax.set_xlabel("综合得分（五项指标等权合成）", fontsize=7.2, labelpad=3)
    ax.grid(True, axis="x", color="#eeeae0", lw=0.35, zorder=0)
    ax.set_axisbelow(True)

    ax.annotate("最强基线", xy=(rows[-1][1], len(rows) - 1),
                xytext=(rows[-1][1] + 0.014, len(rows) - 1),
                fontsize=6.0, color=OCHRE, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=OCHRE, lw=0.5))
    ax.text(0.945, len(rows) + 0.66, "均值 %.3f ± %.3f（1.96σ）" % (c0m, c0s * 1.96),
            fontsize=5.9, color=TEAL, ha="right", va="bottom")

    fig.text(0.012, 0.975, "（a）与 13 个基线的综合得分对比（测试机组 11 / 14 / 15 / 20）",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.032,
             "基线均以同一协议在同一测试机组上重评；菱形为 9 个种子的均值与 1.96σ 区间。"
             "最强基线 Moirai %.3f，次强 MOMENT %.3f，其余 11 个均低于 0.70。"
             % (rows[-1][1], rows[-2][1]),
             fontsize=6.2, color=SUB, ha="left", va="center")
    save(fig, "p04_基线方法对比.png")


# ============================================================
# p05  五项指标的小多图
# ============================================================
def fig_p05():
    st = load_json("statistical_tests.json")
    bl = base5()
    seeds, sd = seeds5()
    keys = list(bl.keys())
    metrics = [("composite", "综合得分 ↑"), ("f1", "F1 ↑"), ("auc_late", "后期 AUC ↑"),
               ("acc", "准确率 ↑"), ("fpr", "误报率 FPR ↓")]

    # 行顺序：按综合得分升序，本方法置顶
    order = sorted(keys, key=lambda k: bl[k])
    rows = order + ["C0_seed42"]

    fig = plt.figure(figsize=(W_FIG, 126 * MM))
    ax = fig.add_axes([0.225, 0.125, 0.755, 0.770])

    ny = len(rows)
    for xi, (mk, title) in enumerate(metrics):
        if mk == "composite":
            vals = np.array([(bl[r] if r != "C0_seed42" else float(seeds.mean())) for r in rows])
        else:
            vals = np.array([st[r][mk]["baseline"] if r != "C0_seed42"
                             else st[r][mk]["c0_mean"] for r in rows])
        # 秩归一化：同列内按优劣排名，避免极值把其余点压扁
        raw = vals.copy()
        if mk == "fpr":
            raw = -raw
        ranks = np.argsort(np.argsort(raw))       # 0 = 最差
        norm = ranks / max(len(rows) - 1, 1)
        cmap = SEQ_TEAL
        for yi, r in enumerate(rows):
            y = yi
            v = vals[yi]; n = norm[yi]
            s = 30 + 120 * n
            c = cmap(0.28 + 0.64 * n)
            ax.scatter([xi - 0.17], [y], s=s, color=c, edgecolor="none", zorder=3)
            ax.text(xi + 0.06, y, "%.3f" % v, fontsize=5.2, color=SUB, ha="left", va="center",
                    zorder=4)
        ax.text(xi, ny + 0.55, title, fontsize=6.8, color=INK, ha="center", va="bottom")
        ax.text(xi, ny + 0.12, "区间 %.3f–%.3f" % (vals.min(), vals.max()), fontsize=5.6,
                color=SUB, ha="center", va="bottom")

    ax.set_xlim(-0.55, len(metrics) - 0.45)
    ax.set_ylim(-0.75, ny + 0.95)
    ax.set_xticks([])
    ax.set_yticks(list(range(ny)))
    ax.set_yticklabels([NAME_MAP[r] for r in rows], fontsize=6.8)
    ax.tick_params(axis="y", pad=4, length=0)
    for lab in ax.get_yticklabels()[-1:]:
        lab.set_color(TEAL)
    for s in ["top", "right", "bottom", "left"]:
        ax.spines[s].set_visible(False)
    for xi in range(len(metrics)):
        ax.axvline(xi - 0.5, color="#f0ece3", lw=0.5, zorder=0)

    fig.text(0.012, 0.982, "（b）13 个基线与 Chronos-FRD 在五项指标上的气泡矩阵（数值为原始实测值）",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.082,
             "归一化口径：每列按该指标在本列 14 个对象中的排名映射气泡面积与颜色深浅（误报率取反），"
             "因此气泡只表示列内的相对优劣，格内数字为未经变换的原始值。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.048,
             "Chronos-FRD 一行取 9 个种子的均值，标准差分别为：综合得分 0.0183、F1 0.0183、"
             "后期 AUC 0.0048、准确率 0.0232、误报率 0.0441。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    save(fig, "p05_五指标对照.png")


# ============================================================
# p06  消融实验（哑铃图）
# ============================================================
def fig_p06():
    ab = load_json("ablation_v3_final.json")
    order = ["full", "noVAE", "noRecon", "noFiLM", "restoreIN"]
    label = {"full": "完整配置", "noVAE": "去变分（noVAE）", "noRecon": "去重构（noRecon）",
             "noFiLM": "去工况调制（noFiLM）", "restoreIN": "恢复 InstanceNorm"}
    # 取 best_metrics_5：五项阈值下挑出的指标快照。best_metrics 是八项阈值下的快照，
    # 拿它现算五项会得到「八项阈值下的五项分」，noVAE/noRecon/noFiLM 三组偏低 0.008~0.011。
    metrics = [("best_composite_5", "综合得分 ↑", 3), ("f1", "F1 ↑", 3),
               ("auc_late", "后期 AUC ↑", 3), ("fpr", "误报率 FPR ↓", 3)]

    fig = plt.figure(figsize=(W_FIG, 96 * MM))
    gs = fig.add_gridspec(1, 4, left=0.135, right=0.975, top=0.845, bottom=0.185, wspace=0.14)

    for j, (mk, title, dec) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, j])
        vs = []
        for k in order:
            m5 = ab[k]["best_metrics_5"]
            vs.append(c5(m5) if mk == "best_composite_5" else m5[mk])
        base = vs[0]
        yy = np.arange(len(order))[::-1]
        for i, v in enumerate(vs):
            ax.plot([base, v], [yy[i], yy[i]],
                    color=(TEAL if i == 0 else RED),
                    lw=(0.9 if i == 0 else 0.7), ls="-",
                    zorder=3, alpha=(0.9 if i == 0 else 0.6))
        ax.plot([base], [yy[0]], "D", ms=4.8, mfc=TEAL, mec=TEAL, zorder=5)
        for i in range(1, len(order)):
            ax.plot([vs[i]], [yy[i]], "o", ms=4.2, mfc=RED, mec=RED, zorder=5)
        ax.axvline(base, color=TEAL, lw=0.5, ls=(0, (1.2, 1.2)), zorder=1, alpha=0.7)
        for i, v in enumerate(vs):
            ax.text(v, yy[i] + 0.58, "%.3f" % v, fontsize=5.4, ha="center", va="bottom",
                    color=(TEAL if i == 0 else SUB), zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.set_yticks(yy)
        ax.set_yticklabels([label[k] for k in order] if j == 0 else [""] * len(order), fontsize=6.4)
        ax.set_ylim(-0.9, len(order) + 0.45)
        lo, hi = min(vs), max(vs)
        pad = (hi - lo) * 0.20 + 0.004
        ax.set_xlim(lo - pad, hi + pad * 1.35)
        ax.set_title(title, fontsize=7.0, color=INK, loc="left", pad=3)
        ax.tick_params(axis="x", labelsize=5.6)
        ax.grid(True, axis="x", color="#eeeae0", lw=0.3)
        ax.set_axisbelow(True)

    # 阈值口径注脚
    fig.text(0.012, 0.975, "（c）消融实验：逐项移除关键组件后的性能变化（seed 42，单配置重训）",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.105,
             "阈值口径：五组配置各自在健康验证集上按综合得分选取最优阈值，所选阈值来源不同——"
             "完整配置、去变分与去重构为 max_P99，去工况调制为 max_P90，恢复 InstanceNorm 为 max_P85。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.072,
             "因此各组横轴并非同一阈值下的结果；纵向比较反映的是「整条流水线的最优可达性能」，"
             "而非单一阈值下的严格对照。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.039,
             "菱形为完整配置，圆点为其余配置，红色表示相对完整配置的明显退化。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    save(fig, "p06_消融实验.png")


# ============================================================
# p07  9 个随机种子的稳定性
# ============================================================
def fig_p07():
    sd = load_json("seed_results_9seeds.json")
    ks = list(sd.keys())
    comp = np.array([c5(sd[k]) for k in ks])
    f1 = np.array([sd[k]["f1"] for k in ks])
    fpr = np.array([sd[k]["fpr"] for k in ks])
    thr = [sd[k]["threshold"] for k in ks]

    fig = plt.figure(figsize=(W_FIG, 94 * MM))
    ax = fig.add_axes([0.085, 0.345, 0.885, 0.505])
    x = np.arange(len(ks))
    ax.bar(x, comp, width=0.56, color=SLATE, alpha=0.80, edgecolor="none", zorder=2)
    ax.axhline(comp.mean(), color=RED, lw=0.8, ls=(0, (3, 1.6)), zorder=3)
    ax.text(len(ks) - 0.55, comp.mean(), "均值 %.3f" % comp.mean(), fontsize=6.0, color=RED,
            ha="right", va="bottom", zorder=6,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(thr, fontsize=5.6)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for i, t in enumerate(thr):
        ax.get_xticklabels()[i].set_color(RED if t in ("P90", "P93") else GREY)
    ax.set_ylim(0.838, 0.912)
    ax.set_xlim(-0.6, len(ks) - 0.15)
    ax.set_ylabel("综合得分", fontsize=7.0)
    ax.grid(True, axis="y", color="#eeeae0", lw=0.35)
    ax.set_axisbelow(True)
    for i in x:
        ax.text(i, comp[i] + 0.008, "%.3f" % comp[i], fontsize=5.6, color=SUB,
                ha="center", va="bottom", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))

    ax2 = fig.add_axes([0.085, 0.155, 0.885, 0.115])
    ax2.bar(x, fpr, width=0.56, color=OCHRE, alpha=0.55, edgecolor="none")
    ax2.set_xlim(-0.6, len(ks) - 0.15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ks, fontsize=6.6)
    ax2.set_xlabel("随机种子", fontsize=7.0, labelpad=2)
    ax2.set_ylabel("误报率 FPR", fontsize=6.4)
    ax2.tick_params(axis="y", labelsize=5.6)
    ax2.set_ylim(0.09, 0.235)
    ax2.grid(True, axis="y", color="#eeeae0", lw=0.3)
    ax2.set_axisbelow(True)
    for i in x:
        ax2.text(i, fpr[i] + 0.0035, "%.3f" % fpr[i], fontsize=5.4, color=SUB,
                 ha="center", va="bottom")

    fig.text(0.012, 0.985, "（d）9 个随机种子的稳定性：柱为综合得分，柱下标为所选阈值百分位",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.050,
             "阈值百分位在种子间并不统一（P90 / P93 / P97 / P99 四种），"
             "故本图呈现的是各种子在自选阈值下的性能。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.024,
             "下段误报率的纵轴自 0.09 起截断以放大差异；综合得分标准差 %.4f。" % comp.std(),
             fontsize=6.0, color=SUB, ha="left", va="top")
    save(fig, "p07_九种子稳定性.png")


def fig_p08():
    d = load_json("all_experiment_data.json")
    recs = {}
    for g in ["cross_dataset_gpu0.json", "cross_dataset_gpu1.json", "cross_dataset_gpu2.json"]:
        for k, v in d[g].items():
            recs[v["dataset"]] = v
    order = sorted(recs, key=lambda k: recs[k]["best_composite"])
    comp = np.array([recs[k]["best_composite"] for k in order])
    f1 = np.array([recs[k]["best_metrics"]["f1"] for k in order])
    fpr = np.array([recs[k]["best_metrics"]["fpr"] for k in order])
    thr = [recs[k]["best_score"].split("_")[1] for k in order]

    fig = plt.figure(figsize=(W_FIG, 84 * MM))
    ax = fig.add_axes([0.105, 0.255, 0.745, 0.595])

    yy = np.arange(len(order))
    for i in range(len(order)):
        # 棒棒糖：从轴左端起一条细基线，端点实心圆标出分值；端点位置即数值，长度不代表数值
        ax.plot([0.655, comp[i]], [yy[i], yy[i]], "-",
                color=(RED if order[i] == order[0] else SLATE),
                lw=1.5, alpha=(0.85 if order[i] == order[0] else 0.72), zorder=2)
        ax.plot([comp[i]], [yy[i]], "o", ms=4.4,
                mfc=(RED if order[i] == order[0] else SLATE),
                mec=(RED if order[i] == order[0] else SLATE), zorder=4)
        ax.plot([f1[i]], [yy[i]], "o", ms=3.4, mfc="white", mec=TEAL, mew=0.9, zorder=5)
    ax.axvline(comp.mean(), color=GREY, lw=0.8, ls=(0, (3, 1.6)), zorder=3)
    ax.text(comp.mean() + 0.002, len(order) - 0.28, "均值 %.3f" % comp.mean(),
            fontsize=5.9, color=GREY, ha="left", va="bottom")
    main = c5(load_json("ablation_v3_final.json")["full"]["best_metrics"])
    ax.axvline(main, color=TEAL, lw=0.9, ls=(0, (5, 2)), zorder=3)
    ax.text(main - 0.003, len(order) - 0.28, "主实验 %.3f" % main, fontsize=5.9, color=TEAL,
            ha="right", va="bottom")

    for i in range(len(order)):
        ax.text(max(comp[i], f1[i]) + 0.005, yy[i], "%.3f · %s" % (comp[i], thr[i]),
                fontsize=5.6, color=SUB, ha="left", va="center", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    ax.set_yticks(yy)
    ax.set_yticklabels(order, fontsize=7.0)
    ax.set_ylim(-0.75, len(order) - 0.05)
    ax.set_xlim(0.652, 0.915)
    ax.set_xlabel("综合得分", fontsize=7.0)
    ax.grid(True, axis="x", color="#eeeae0", lw=0.35)
    ax.set_axisbelow(True)

    fig.text(0.012, 0.982, "（e）跨 7 个 N-CMAPSS 子集的零样本迁移性能（同一模型、未重训）",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.118,
             "实心圆为综合得分（位置即数值，横轴自 0.66 起截断，线的长度不代表分值），右侧标注所选阈值百分位；空心圆为 F1。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.072,
             "阈值仍由各子集健康验证集自选（P93 四例、P95 一例、P97 两例），故横轴不是同一阈值下的严格对照。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.026,
             "F1 区间 0.663–0.864，误报率区间 0.098–0.300；最弱子集 DS08a（0.777）以召回偏低为主因。",
             fontsize=6.0, color=SUB, ha="left", va="top")
    save(fig, "p08_跨子集迁移.png")


def fig_p09():
    d = load_json("all_experiment_data.json")
    sc = d["ablation_gpu0.json"]["full"]["all_scores"]
    aggs = [("max", "取窗口内最大值"), ("mean", "取窗口内均值"),
            ("top3", "取前三个最大值均值"), ("latehalf", "取后半段均值")]
    pcts = ["P85", "P90", "P93", "P95", "P97", "P99"]
    cols = {"max": TEAL, "mean": SLATE, "top3": OCHRE, "latehalf": GREY}
    lws = {"max": 1.6, "mean": 0.9, "top3": 0.9, "latehalf": 0.9}

    def comp_of(k):
        v = sc[k]
        return v["composite_5"]

    panels = [("composite", "综合得分"), ("f1", "F1"), ("fpr", "误报率 FPR"), ("acc", "准确率")]
    fig = plt.figure(figsize=(W_FIG, 112 * MM))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.842, bottom=0.232,
                          hspace=0.40, wspace=0.185)
    x = np.arange(len(pcts))

    for idx, (mk, title) in enumerate(panels):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        for ai, (a, _) in enumerate(aggs):
            ys = np.array([comp_of("%s_%s" % (a, p)) if mk == "composite"
                           else sc["%s_%s" % (a, p)][mk] for p in pcts])
            ax.plot(x, ys, "-", color=cols[a], lw=lws[a], marker="o", ms=2.6,
                    mfc=cols[a], mec=cols[a], zorder=3, label=_)
            bi = int(ys.argmax() if mk != "fpr" else ys.argmin())
            # 最优点圆圈按聚合方式做极小水平错位，避免同档多线重叠成一团
            offx = [-0.07, -0.025, 0.025, 0.07][ai] if len(aggs) == 4 else 0.0
            ax.plot([x[bi] + offx], [ys[bi]], "o", ms=4.1, mfc="none",
                    mec=cols[a], mew=0.8, zorder=5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi)
        ax.set_xticks(x)
        ax.set_xticklabels(["P%d" % int(p[1:]) for p in pcts], fontsize=6.2)
        if idx >= 2:
            ax.set_xlabel("健康验证集阈值百分位", fontsize=6.6, labelpad=2)
        ax.set_title(title + (" ↓" if mk == "fpr" else " ↑"), fontsize=7.0, color=INK,
                     loc="left", pad=3)
        ax.grid(True, color="#eeeae0", lw=0.3)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        if idx == 0:
            hs, ls = ax.get_legend_handles_labels()
            fig.legend(hs, ls, loc="upper right", bbox_to_anchor=(0.985, 0.978), ncol=2,
                       fontsize=5.4, frameon=False, handlelength=1.3, columnspacing=1.4,
                       labelspacing=0.22, borderaxespad=0.0)

    fig.text(0.012, 0.982, "（f）阈值百分位 × 异常分数聚合方式的联合敏感性（完整配置，seed 42）",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.163,
             "横轴为 6 档候选阈值，四条线为 4 种窗口分数聚合方式；圆圈标出各线在该指标下的最优点。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.120,
             "低阈值段（P85–P93）后半均值与均值类比最大聚合高 0.03–0.06，P97 之后回落；"
             "P99 处最大聚合反超达 0.901，次优前三均值 0.897。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.077,
             "综合得分 =（后期 AUC + 全段 AUC + F1 + 准确率 + 1 − 误报率）/ 5；"
             "两个 AUC 不随阈值变化。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.034,
             "曲线起伏来自 F1 与准确率；误报率随阈值收紧单调下降，P99 处四支降至 0.10–0.13。",
             fontsize=6.1, color=SUB, ha="left", va="top")
    save(fig, "p09_阈值敏感性.png")


def fig_p10():
    import numpy as np
    npz = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=True)
    scores = npz["test_scores_max"].astype(float)
    y = npz["test_y"].astype(bool)
    units = npz["test_units"].astype(int)
    THR = float(np.percentile(npz["val_scores_max"].astype(float), 99))
    KS = 3

    def weak3(v):
        if len(v) < KS:
            return -1
        c = (v > THR).astype(int)
        s = np.convolve(c, np.ones(KS, dtype=int), mode="valid")
        idx = np.where(s >= KS)[0]
        return int(idx[0] + KS - 1) if len(idx) else -1

    fig = plt.figure(figsize=(W_FIG, 116 * MM))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.858, bottom=0.155,
                          hspace=0.42, wspace=0.225)
    order = [11, 14, 15, 20]

    for i, u in enumerate(order):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        s = scores[units == u]
        lab = y[units == u]
        n = len(s)
        t = np.arange(n) * 60 / 3600.0
        onset = int(np.argmax(lab)) if lab.any() else n
        k = 61
        med = np.array([np.median(s[max(0, j - k // 2):j + k // 2 + 1]) for j in range(0, n, 3)])
        tt = t[::3][:len(med)]

        # 阶段色带
        ax.axvspan(t[0], t[onset], color="#eeece6", lw=0, zorder=0)
        ax.axvspan(t[onset], t[-1], color="#f7ead8", lw=0, zorder=0)
        ax.axhline(THR, color=RED, lw=0.7, ls=(0, (3, 1.6)), zorder=3)
        ax.semilogy(tt, med, "-", color=TEAL, lw=0.9, zorder=4)
        ax.axvline(t[onset], color=GREY, lw=0.6, ls=":", zorder=3)

        # 只在标签起点之后搜索检出时刻，健康段越线按误报单独统计
        al = -1
        if onset < n:
            rel = weak3(s[onset:])
            al = onset + rel if rel >= 0 else -1
        if al > 0:
            ax.plot([t[al]], [s[al]], "v", ms=3.8, mfc=OCHRE, mec=OCHRE, zorder=6)
        ax.set_xlim(0, t[-1])
        lo = max(np.nanmin(med), 1e-5)
        ax.set_ylim(lo * 0.55, np.nanmax(s) * 1.9)
        ax.set_title("机组 #%d　%d 窗 / %.0f h" % (u, n, t[-1]), fontsize=6.8, color=INK,
                     loc="left", pad=3)
        ax.set_xlabel("运行时间 / h", fontsize=6.4, labelpad=1)
        if i % 2 == 0:
            ax.set_ylabel("窗口异常分数", fontsize=6.4)
        ax.tick_params(labelsize=5.6)
        ax.grid(True, axis="y", color="#efece5", lw=0.25)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)

        # 关键读数
        health_over = (s[lab == False] > THR).mean() * 100 if (lab == False).any() else 0
        delta = (t[al] - t[onset]) if al > 0 else 0.0
        ax.text(0.015, 0.955, "标签起点 %.0f h　健康段越线 %.1f%%" % (t[onset], health_over),
                transform=ax.transAxes, fontsize=5.3, color=SUB, ha="left", va="top")
        ax.text(0.015, 0.885, "首次 k=3 告警 %s" % ("%.0f h（Δ%+.1f h）" % (t[al], delta) if al > 0 else "未触发"),
                transform=ax.transAxes, fontsize=5.3, color=OCHRE, ha="left", va="top")

    fig.text(0.012, 0.982, "（g）四台测试机组的异常分数轨迹与告警位置",
             fontsize=7.2, color=INK, ha="left", va="top")
    fig.text(0.012, 0.098,
             "浅灰底为健康段、浅赭底为退化段（以 test_y 标签起点划分）；青线为 61 窗滑动中位数，"
             "红虚线为健康验证集 P99 阈值（%.5f），三角为首次连续 3 窗越线的确认告警。" % THR,
             fontsize=5.9, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.052,
             "四台机组健康段的分数跨 3–4 个数量级，坐标取对数；#11 在标签起点后仍有约 2.2 h 才确认告警，"
             "其余三台为 0–1.6 h。",
             fontsize=5.9, color=SUB, ha="left", va="top")
    fig.text(0.012, 0.014,
             "Δ 为首次确认告警时刻减去标签起点，正值表示告警晚于标签起点，不是提前量。",
             fontsize=5.9, color=SUB, ha="left", va="top")
    save(fig, "p10_四机组分数轨迹.png")


if __name__ == "__main__":
    style()
    fig_p01()
    fig_p02()
    fig_p03()
    fig_p04()
    fig_p05()
    fig_p06()
    fig_p07()
    fig_p08()
    fig_p09()
    fig_p10()
    print("done")
