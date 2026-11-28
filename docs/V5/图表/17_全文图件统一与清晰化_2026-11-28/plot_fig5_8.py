# -*- coding: utf-8 -*-
"""图 5-8：FDI、AeroEngine 与 GT-SysID 配对/动态对照。

保留原图数据与三面板结构；统一为论文深青—赭金—灰蓝配色，
将说明性英文改为中文，专业数据集名、指标名和通道名保留。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thesis_figure_style import (
    MM, TEAL, OCHRE, SLATE, use_style, save_figure, staggered_bar_labels,
)

AUTH = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\03_实验数据")
TSFM = Path(r"D:\Development\paper\code\results\json")
formal = json.loads(Path(
    r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\04_实验结果汇总\核心正式实验结果汇总_2026-11-19.json"
).read_text(encoding="utf-8"))

use_style(9.0)
fig, axes = plt.subplots(1, 3, figsize=(160 * MM, 64 * MM), constrained_layout=True)

# (a) FDI 观测—真值配对
ax = axes[0]
ds = ["DS03", "DS04"]
auc = [formal["fdi_ds03"]["overall"]["auc"], formal["fdi_ds04"]["overall"]["auc"]]
top1 = [formal["fdi_ds03"]["overall"]["top1"], formal["fdi_ds04"]["overall"]["top1"]]
top3 = [formal["fdi_ds03"]["overall"]["top3"], formal["fdi_ds04"]["overall"]["top3"]]
x = np.arange(len(ds))
w = 0.26
containers = []
for off, vals, color, lab in (
    (-w, auc, TEAL, "AUC"), (0, top1, OCHRE, "Top-1"), (w, top3, SLATE, "Top-3")
):
    bars = ax.bar(x + off, vals, w, color=color, label=lab)
    containers.append(bars)
ax.set_xticks(x, ds)
ax.set_ylim(0, 1.17)
staggered_bar_labels(ax, containers, fontsize=7.1, min_gap_fraction=0.05)
ax.set_ylabel("指标值")
ax.set_title("(a) FDI 观测—真值配对", loc="left", pad=5)
ax.legend(fontsize=7.2, loc="upper left", ncols=3, handlelength=1.2,
          columnspacing=0.8, borderaxespad=0.1)
ax.grid(axis="y")
ax.set_axisbelow(True)

# (b) AeroEngine 噪声与跨个体对照
ax = axes[1]
eb = json.loads((TSFM / "AeroEngine" / "engineB_E3_residual.json").read_text(encoding="utf-8"))
ebn3 = json.loads((TSFM / "AeroEngine" / "engineB_noise3_E3_residual.json").read_text(encoding="utf-8"))
conds = ["噪声 0", "噪声 2", "B 机组", "B 机组\n噪声 3"]
win = [formal["aero_noise0"]["window_level"]["auc"], formal["aero_noise2"]["window_level"]["auc"],
       eb["window_level"]["auc"], ebn3["window_level"]["auc"]]
fli = [formal["aero_noise0"]["flight_level"]["auc"], formal["aero_noise2"]["flight_level"]["auc"],
       eb["flight_level"]["auc"], ebn3["flight_level"]["auc"]]
x = np.arange(len(conds))
w = 0.36
b1 = ax.bar(x - w / 2, win, w, color=TEAL, label="窗口 AUC")
b2 = ax.bar(x + w / 2, fli, w, color=OCHRE, label="飞行级 AUC")
ax.set_xticks(x, conds)
ax.tick_params(axis="x", labelsize=7.3)
ax.set_ylim(0, 1.22)
staggered_bar_labels(ax, [b1, b2], fontsize=6.9, min_gap_fraction=0.055)
ax.set_ylabel("AUC")
ax.set_title("(b) AeroEngine 残差鲁棒性", loc="left", pad=5)
ax.legend(fontsize=7.2, loc="upper left", ncols=2, handlelength=1.2,
          columnspacing=1.0, borderaxespad=0.1)
ax.grid(axis="y")
ax.set_axisbelow(True)

# (c) GT-SysID 分目标动态增益
ax = axes[2]
gt = pd.read_csv(TSFM / "GT_SysID" / "by_target.csv")
targets = gt["target"].tolist()
gains = gt["gain_no_driver_mean"].tolist()
bars = ax.bar(targets, gains, 0.56, color=TEAL)
ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7.1)
ax.set_ylim(0, 0.42)
ax.set_ylabel("平均 NRMSE 增益")
ax.set_title("(c) GT-SysID 动态历史增益", loc="left", pad=5)
ax.grid(axis="y")
ax.set_axisbelow(True)

out = Path(__file__).resolve().parent / "output"
out.mkdir(exist_ok=True)
(out / "fig5_8_data.json").write_text(json.dumps({
    "fdi_datasets": ds, "fdi_auc": auc, "fdi_top1": top1, "fdi_top3": top3,
    "aero_conditions": conds, "aero_window_auc": win, "aero_flight_auc": fli,
    "gt_targets": targets, "gt_mean_nrmse_gain": gains,
}, ensure_ascii=False, indent=2), encoding="utf-8")
save_figure(fig, "fig-fdi-aero-gt-supplement")
