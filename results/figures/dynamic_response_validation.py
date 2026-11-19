from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORK = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace")
DATA = Path(r"D:\Development\paper\data\main")
THESIS = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\2-论文过程\Yet-Another-LaTeX-Template-for-NPU-Thesis")
AUTHORITATIVE = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\03_实验数据")
RESULTS = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\04_实验结果汇总")

mgt_summary = pd.read_csv(WORK / "mgt_model_comparison/metrics_summary.csv")
ind_summary = pd.read_csv(WORK / "independent_dynamic/metrics_summary.csv")
formal = json.loads((RESULTS / "核心正式实验结果汇总_2026-11-19.json").read_text(encoding="utf-8"))
aero_b = json.loads((WORK / "aero_results/aero_f0b_E3_residual.json").read_text(encoding="utf-8"))
aero_n3 = json.loads((WORK / "aero_results_noise3/aero_f0b_E3_residual.json").read_text(encoding="utf-8"))
gt = json.loads(Path(r"D:\d\weixw\Documents\deepseek-harness\default-workspace\gt_dynamic_all\verdict.json").read_text(encoding="utf-8"))

summary = {
    "uci_mgt_model_comparison": mgt_summary.to_dict(orient="records"),
    "independent_dynamic_injection": ind_summary.to_dict(orient="records"),
    "fdi_ds03": formal["fdi_ds03"]["overall"],
    "fdi_ds04": formal["fdi_ds04"]["overall"],
    "aero_engineB": {"window": aero_b["window_level"], "flight": aero_b["flight_level"]},
    "aero_engineB_noise3": {"window": aero_n3["window_level"], "flight": aero_n3["flight_level"]},
    "gt_other_trajectories": gt,
    "notes": [
        "Independent and UCI-MGT injection results use synthetic anomalies on real normal data.",
        "FDI obs-truth is a privileged reference upper bound, not a deployment input.",
        "EngineA Noise3 is absent locally; Noise3 was evaluated on EngineB with EngineA training.",
    ],
}
AUTHORITATIVE.mkdir(parents=True, exist_ok=True)
(AUTHORITATIVE / "supplemental_validation_2026-11-19.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.grid": True, "grid.alpha": 0.25})
fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), constrained_layout=True)

mgt = pd.read_csv(DATA / "UCI_MGT_EE_微燃机电能预测/test/ex_4.csv")
t = mgt.time.to_numpy() / 3600
ax = axes[0, 0]
ax.plot(t, mgt.input_voltage, color="#2166ac", label="Input voltage (V)")
ax.set_xlabel("Time (h)")
ax.set_ylabel("Input voltage (V)", color="#2166ac")
ax2 = ax.twinx()
ax2.plot(t, mgt.el_power, color="#d6604d", alpha=0.85, label="Electrical power (W)")
ax2.set_ylabel("Electrical power (W)", color="#d6604d")
ax.set_title("(a) UCI-MGT ex_4: complete control-response trajectory", loc="left", fontweight="bold")

ind = pd.read_excel(DATA / "Independent_GasTurbine_5.68MW_2017H2/Revised_Data_Turbine.xlsx", sheet_name="Filtered")
ind = ind[(ind["Gas fuel flow"] > 0) & (ind["Real power"] > 0)].reset_index(drop=True)
ax = axes[0, 1]
x = np.arange(len(ind))
for col, color, label in [("Real power", "#2166ac", "Real power"), ("Turbine temperature T5 #1", "#d6604d", "T5 #1")]:
    y = ind[col].to_numpy(dtype=float)
    y = (y - y.mean()) / max(y.std(), 1e-9)
    ax.plot(x, y, color=color, linewidth=0.8, label=label)
ax.set_xlabel("Relative running hour")
ax.set_ylabel("Standardized value")
ax.legend(loc="best")
ax.set_title("(b) Independent GT: power and temperature responses", loc="left", fontweight="bold")

ax = axes[1, 0]
models = ["arx", "narx", "kalman"]
labels = ["ARX", "NARX", "State-space"]
values = [float(mgt_summary.loc[mgt_summary.model == m, "auc_median"].iloc[0]) for m in models]
colors = ["#1b9e77", "#d6604d", "#7570b3"]
bars = ax.bar(labels, values, color=colors, width=0.55)
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Median AUC")
ax.set_title("(c) UCI-MGT: controlled relationship-anomaly comparison", loc="left", fontweight="bold")

ax = axes[1, 1]
order = ["Real power", "Turbine temperature T5 #1", "Turbine Exhaust temperature T7 (Average)"]
labels = ["Power", "T5 #1", "T7"]
values = [float(ind_summary.loc[ind_summary.target == t, "auc_median"].iloc[0]) for t in order]
bars = ax.bar(labels, values, color=["#1b9e77", "#2166ac", "#7570b3"], width=0.55)
ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Median AUC")
ax.set_title("(d) Independent GT: synthetic injections on real normal data", loc="left", fontweight="bold")

fig.savefig(THESIS / "figures/fig-dynamic-response-validation.png", dpi=220, bbox_inches="tight")
print(THESIS / "figures/fig-dynamic-response-validation.png")
print(AUTHORITATIVE / "supplemental_validation_2026-11-19.json")
