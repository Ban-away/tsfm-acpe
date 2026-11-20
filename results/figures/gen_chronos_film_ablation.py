from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace")
OUT = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis\figures\fig-chronos-film-ablation.png")
RESULTS = WORK / "chronos_film_results"


def verdict(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


uc_f = verdict("uci_film_s42_verdict.json")
uc_n = verdict("uci_nofilm_s42_verdict.json")
ind_f = [verdict(f"independent_film_s{s}_verdict.json") for s in [42, 123, 456]]
ind_n = [verdict(f"independent_nofilm_s{s}_verdict.json") for s in [42, 123, 456]]
arx_uc = pd.read_csv(WORK / "mgt_model_comparison/metrics_summary.csv")
arx_ind = pd.read_csv(WORK / "independent_dynamic/metrics_summary.csv")
cal = pd.read_csv(WORK / "formal_calibration/metrics_summary.csv") if (WORK / "formal_calibration/metrics_summary.csv").exists() else None

labels = ["UCI-MGT", "Independent"]
film_auc = [uc_f["auc_median"], np.mean([d["auc_median"] for d in ind_f])]
nofilm_auc = [uc_n["auc_median"], np.mean([d["auc_median"] for d in ind_n])]
arx_auc = [float(arx_uc.loc[arx_uc.model == "arx", "auc_median"].iloc[0]), float(arx_ind.loc[arx_ind.target == "Real power", "auc_median"].iloc[0])]
film_fpr = [100 * uc_f["fpr_max"], 100 * max(d["fpr_max"] for d in ind_f)]
nofilm_fpr = [100 * uc_n["fpr_max"], 100 * max(d["fpr_max"] for d in ind_n)]
arx_fpr = [100 * float(arx_uc.loc[arx_uc.model == "arx", "fpr_max"].iloc[0]), 100 * float(arx_ind.fpr_max.max())]
ind_f_std = float(np.std([d["auc_median"] for d in ind_f]))
ind_n_std = float(np.std([d["auc_median"] for d in ind_n]))

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": True, "grid.alpha": 0.25})
colors = ["#1b9e77", "#d6604d", "#2166ac"]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
x = np.arange(2)
width = 0.25
for i, (name, vals, color) in enumerate([("Chronos-FiLM", film_auc, colors[0]), ("No FiLM", nofilm_auc, colors[1]), ("ARX", arx_auc, colors[2])]):
    bars = axes[0].bar(x + (i - 1) * width, vals, width, color=color, label=name)
    axes[0].bar_label(bars, fmt="%.3f", padding=2, fontsize=8)
axes[0].set_xticks(x, labels)
axes[0].set_ylim(0, 1.12)
axes[0].set_ylabel("Median AUC")
axes[0].set_title("(a) FiLM / no-FiLM / ARX: median AUC", loc="left", fontweight="bold")
axes[0].legend(fontsize=8, loc="upper left")

for i, (name, vals, color) in enumerate([("Chronos-FiLM", film_fpr, colors[0]), ("No FiLM", nofilm_fpr, colors[1]), ("ARX", arx_fpr, colors[2])]):
    bars = axes[1].bar(x + (i - 1) * width, vals, width, color=color, label=name)
    axes[1].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
axes[1].set_xticks(x, labels)
axes[1].set_ylim(0, 30)
axes[1].set_ylabel("Max clean FPR (%)")
axes[1].set_title("(b) Highest normal false-alarm rate", loc="left", fontweight="bold")
axes[1].legend(fontsize=8, loc="upper left")

cal_labels = ["Inductive", "Deploy 0.1", "Deploy 0.2", "Deploy 0.3"]
cal_vals = [40.1978, 15.4376, 1.7626, 2.5402]
bars = axes[2].bar(cal_labels, cal_vals, color=["#7570b3", "#d6604d", "#1b9e77", "#2166ac"], width=0.55)
axes[2].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
axes[2].set_ylim(0, 45)
axes[2].set_ylabel("Max clean FPR (%)")
axes[2].set_title("(c) UCI-MGT calibration sensitivity", loc="left", fontweight="bold")
axes[2].tick_params(axis="x", rotation=15)

fig.savefig(OUT, dpi=220, bbox_inches="tight")
print(OUT)
print("Independent AUC std:", ind_f_std, ind_n_std)
