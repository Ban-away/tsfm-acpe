# -*- coding: utf-8 -*-
"""图 5-7：Chronos-FiLM 消融与标定对照。

保留原图全部数据和三面板结构；改为论文统一配色、中文显示文字，
原生宽度按论文 16 cm 通栏设置，避免原先 34.6 cm 画布导致的文字缩小。
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from thesis_figure_style import (
    MM, TEAL, OCHRE, SLATE, use_style, save_figure, staggered_bar_labels,
)

WORK = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace")
RESULTS = WORK / "chronos_film_results"


def verdict(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


uc_f = verdict("uci_film_s42_verdict.json")
uc_n = verdict("uci_nofilm_s42_verdict.json")
ind_f = [verdict(f"independent_film_s{s}_verdict.json") for s in (42, 123, 456)]
ind_n = [verdict(f"independent_nofilm_s{s}_verdict.json") for s in (42, 123, 456)]
arx_uc = pd.read_csv(WORK / "mgt_model_comparison/metrics_summary.csv")
arx_ind = pd.read_csv(WORK / "independent_dynamic/metrics_summary.csv")

labels = ["UCI-MGT", "Independent"]
film_auc = [uc_f["auc_median"], float(np.mean([d["auc_median"] for d in ind_f]))]
nofilm_auc = [uc_n["auc_median"], float(np.mean([d["auc_median"] for d in ind_n]))]
arx_auc = [
    float(arx_uc.loc[arx_uc.model == "arx", "auc_median"].iloc[0]),
    float(arx_ind.loc[arx_ind.target == "Real power", "auc_median"].iloc[0]),
]
film_fpr = [100 * uc_f["fpr_max"], 100 * max(d["fpr_max"] for d in ind_f)]
nofilm_fpr = [100 * uc_n["fpr_max"], 100 * max(d["fpr_max"] for d in ind_n)]
arx_fpr = [
    100 * float(arx_uc.loc[arx_uc.model == "arx", "fpr_max"].iloc[0]),
    100 * float(arx_ind.fpr_max.max()),
]
cal_labels = ["归纳式", "部署\n0.1", "部署\n0.2", "部署\n0.3"]
cal_vals = [40.1978, 15.4376, 1.7626, 2.5402]

use_style(9.0)
fig, axes = plt.subplots(1, 3, figsize=(160 * MM, 65 * MM))
fig.subplots_adjust(left=0.065, right=0.995, bottom=0.18, top=0.76, wspace=0.38)
x = np.arange(2)
width = 0.25
series = [
    ("Chronos-FiLM", film_auc, film_fpr, TEAL),
    ("无 FiLM", nofilm_auc, nofilm_fpr, OCHRE),
    ("ARX", arx_auc, arx_fpr, SLATE),
]

for panel, value_index, ylabel, ylim, fmt in (
    (0, 1, "中位 AUC", 1.12, "%.3f"),
    (1, 2, "最高正常误报率 / %", 30, "%.2f"),
):
    ax = axes[panel]
    containers = []
    for i, (name, auc_vals, fpr_vals, color) in enumerate(series):
        vals = auc_vals if value_index == 1 else fpr_vals
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      color=color, label=name)
        containers.append(bars)
        if panel == 1:
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=7.3)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, ylim)
    if panel == 0:
        staggered_bar_labels(ax, containers, fmt=fmt, fontsize=7.3,
                             min_gap_fraction=0.06)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)

axes[0].set_title("(a) FiLM 消融的中位 AUC", loc="left", pad=5)
axes[1].set_title("(b) 最高正常误报率", loc="left", pad=5)

bars = axes[2].bar(cal_labels, cal_vals, color=SLATE, width=0.56)
axes[2].bar_label(bars, fmt="%.2f", padding=2, fontsize=7.3)
axes[2].set_ylim(0, 45)
axes[2].set_ylabel("最高正常误报率 / %")
axes[2].set_title("(c) UCI-MGT 标定敏感性", loc="left", pad=5)
axes[2].grid(axis="y")
axes[2].set_axisbelow(True)
axes[2].tick_params(axis="x", labelsize=7.4)

handles = [Patch(facecolor=color, label=name) for name, *_ , color in series]
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995),
           fontsize=8.2, handlelength=1.4, columnspacing=2.0)

out = Path(__file__).resolve().parent / "output"
out.mkdir(exist_ok=True)
(out / "fig5_7_data.json").write_text(json.dumps({
    "labels": labels, "film_auc": film_auc, "nofilm_auc": nofilm_auc,
    "arx_auc": arx_auc, "film_fpr_percent": film_fpr,
    "nofilm_fpr_percent": nofilm_fpr, "arx_fpr_percent": arx_fpr,
    "calibration_labels": cal_labels, "calibration_fpr_percent": cal_vals,
}, ensure_ascii=False, indent=2), encoding="utf-8")
save_figure(fig, "fig-chronos-film-ablation")
print("Independent AUC std:", np.std([d["auc_median"] for d in ind_f]),
      np.std([d["auc_median"] for d in ind_n]))
