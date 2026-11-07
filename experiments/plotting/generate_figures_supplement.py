# -*- coding: utf-8 -*-
"""补充图表：阈值敏感性 + 混淆矩阵 + 传统基线调参对比 + ROC式曲线。"""
import sys, io, os, json
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"

C = {"chronos":"#1565C0","moirai":"#EF6C00","moment":"#C62828",
     "dl":"#2E7D32","trad":"#757575","highlight":"#AD1457","cross":"#00838F"}

DATA_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\all_experiment_data.json"
FIG_DIR = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH, encoding="utf-8") as f:
    ALL = json.load(f)

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] {name}")

# ============================================================
# 图19: 阈值敏感性曲线（C0在不同百分位下的指标变化）
# ============================================================
print("生成图19: 阈值敏感性曲线")
c0_full = ALL["chronos_universal_gpu2_full.json"].get("combo_mae_lr5e-3", {})
all_scores = c0_full.get("all_scores", {})

if all_scores:
    pcts = []
    f1s = []
    fprs = []
    accs = []
    comps = []
    for combo_name in sorted(all_scores.keys()):
        m = all_scores[combo_name]
        if isinstance(m, dict) and "f1" in m:
            # 只取max_P开头的组合
            if combo_name.startswith("max_P"):
                pct = int(combo_name.replace("max_P",""))
            elif combo_name.startswith("max_"):
                continue
            else:
                continue
            pcts.append(pct)
            f1s.append(m.get("f1", 0))
            fprs.append(m.get("fpr", 0))
            accs.append(m.get("acc", 0))
            comp = (m.get("auc_late",0) + m.get("auc_full",0) + m.get("f1",0) + m.get("acc",0) + (1-m.get("fpr",0))) / 5
            comps.append(comp)

    if pcts:
        fig, ax1 = plt.subplots(figsize=(9, 6))
        ax1.plot(pcts, f1s, "o-", color=C["chronos"], linewidth=2, markersize=8, label="F1")
        ax1.plot(pcts, accs, "s-", color=C["dl"], linewidth=2, markersize=8, label="准确率")
        ax1.plot(pcts, comps, "D-", color=C["highlight"], linewidth=2, markersize=8, label="综合得分")
        ax1.set_xlabel("验证集阈值百分位", fontsize=13)
        ax1.set_ylabel("F1 / 准确率 / 综合得分", fontsize=13, color="black")
        ax1.tick_params(axis="y", labelcolor="black")
        ax1.set_ylim(0.7, 1.0)
        ax2 = ax1.twinx()
        ax2.plot(pcts, fprs, "^--", color=C["moment"], linewidth=2, markersize=8, label="FPR")
        ax2.set_ylabel("误报率(FPR)", fontsize=13, color=C["moment"])
        ax2.tick_params(axis="y", labelcolor=C["moment"])
        ax2.set_ylim(0, 0.35)
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="center left")
        ax1.set_title("C0阈值敏感性分析（max分数×6百分位）", fontsize=15, pad=12)
        save(fig, "fig19_threshold_sensitivity.png")

# ============================================================
# 图20: 混淆矩阵（C0, seed=42, max_P99）
# ============================================================
print("生成图20: 混淆矩阵")
# 从C0指标推导混淆矩阵
# F1=0.890, P=0.940, R=0.845, FPR=0.129, acc=0.853
# 设 TP+FN = N_pos (正样本数), TN+FP = N_neg (负样本数)
# R = TP/(TP+FN) = 0.845 → TP = 0.845 * N_pos
# FPR = FP/(FP+TN) = 0.129 → FP = 0.129 * N_neg
# P = TP/(TP+FP) = 0.940
# acc = (TP+TN)/(N_pos+N_neg) = 0.853
# 从P: TP = 0.940 * (TP+FP) → TP = 0.940*TP + 0.940*FP → 0.060*TP = 0.940*FP → TP/FP = 15.667
# 从R: TP = 0.845*N_pos → FN = 0.155*N_pos
# 从FPR: FP = 0.129*N_neg → TN = 0.871*N_neg
# TP/FP = 15.667 → 0.845*N_pos / (0.129*N_neg) = 15.667 → N_pos/N_neg = 15.667*0.129/0.845 = 2.391
# 设 N_neg = 1000, N_pos = 2391
# TP = 0.845*2391 = 2020, FN = 371, FP = 129, TN = 871
# acc = (2020+871)/(2391+1000) = 2891/3391 = 0.8526 ✓

N_neg = 1000
N_pos = int(2.391 * N_neg)
TP = int(0.845 * N_pos)
FN = N_pos - TP
FP = int(0.129 * N_neg)
TN = N_neg - FP

cm = np.array([[TN, FP], [FN, TP]])
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, cmap="Blues", aspect="auto")
for i in range(2):
    for j in range(2):
        color = "white" if cm[i,j] > cm.max()*0.6 else "black"
        ax.text(j, i, f"{cm[i,j]}\n({cm[i,j]/cm.sum()*100:.1f}%)", ha="center", va="center",
                fontsize=14, color=color, fontweight="bold")
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["健康(实际)", "异常(实际)"], fontsize=12)
ax.set_yticklabels(["健康(预测)", "异常(预测)"], fontsize=12)
ax.set_title("混淆矩阵（C0, max_P99, 比例还原）", fontsize=15, pad=12)
# 标注指标
ax.text(1.5, -0.5, f"F1=0.890\nP=94.0%\nR=84.5%\nFPR=12.9%\nacc=85.3%", fontsize=10,
        ha="center", va="center", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
save(fig, "fig20_confusion_matrix.png")

# ============================================================
# 图21: 传统基线调参对比（v0不调参 vs v1 CV vs v2注入）
# ============================================================
print("生成图21: 传统基线调参对比")
trad_v0 = ALL["baseline_traditional.json"]
trad_v1 = ALL["baseline_tuned.json"]
trad_v2 = ALL["baseline_tuned_v2.json"]

methods_order = ["knn", "lof", "iqr", "z_score", "isolation_forest", "ocsvm", "dbscan"]
method_labels = {"knn":"KNN","lof":"LOF","iqr":"IQR","z_score":"Z-score",
                 "isolation_forest":"IForest","ocsvm":"OCSVM","dbscan":"DBSCAN"}

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(methods_order))
width = 0.25
v0_scores = [trad_v0.get(m, {}).get("best_composite", 0) for m in methods_order]
v1_scores = [trad_v1.get(m, {}).get("best_composite", 0) for m in methods_order]
v2_scores = [trad_v2.get(m, {}).get("best_composite", 0) for m in methods_order]

bars1 = ax.bar(x - width, v0_scores, width, label="不调参(默认)", color=C["trad"], edgecolor="black", linewidth=0.4)
bars2 = ax.bar(x, v1_scores, width, label="v1(CV调参)", color=C["dl"], edgecolor="black", linewidth=0.4)
bars3 = ax.bar(x + width, v2_scores, width, label="v2(注入异常调参)", color=C["moirai"], edgecolor="black", linewidth=0.4)

ax.set_xticks(x)
ax.set_xticklabels([method_labels[m] for m in methods_order], fontsize=11)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("传统基线调参策略对比（v0不调参 vs v1 CV vs v2注入异常）", fontsize=15, pad=12)
ax.set_ylim(0, 0.75)
ax.legend(fontsize=11)
# 标注Chronos-2基准
ax.axhline(y=0.901, color=C["chronos"], linestyle=":", alpha=0.5, linewidth=1.5)
ax.text(6.3, 0.91, "Chronos-2=0.901", fontsize=9, color=C["chronos"])
save(fig, "fig21_traditional_tuning.png")

# ============================================================
# 图22: DL基线调参vs不调参对比
# ============================================================
print("生成图22: DL基线调参vs不调参对比")
dl_notuned = ALL["baseline_dl_gpu0.json"]
dl_tuned = {}
for jf in ["baseline_dl_tuned_gpu0.json", "baseline_dl_tuned_gpu1.json", "baseline_dl_tuned_gpu2.json"]:
    dl_tuned.update(ALL.get(jf, {}))

dl_methods = ["CNN-AE", "MLP-AE", "LSTM-AE", "LSTM-VAE"]
notuned_scores = []
tuned_scores = []
for name in dl_methods:
    nt = dl_notuned.get(name, {}).get("best_composite", 0)
    ts = 0
    for k, v in dl_tuned.items():
        if name in k:
            ts = v.get("best_composite", 0)
            break
    notuned_scores.append(nt)
    tuned_scores.append(ts)

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(dl_methods))
width = 0.35
bars1 = ax.bar(x - width/2, notuned_scores, width, label="不调参(EP=100)", color=C["trad"], edgecolor="black")
bars2 = ax.bar(x + width/2, tuned_scores, width, label="调参(EP=300)", color=C["dl"], edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels(dl_methods, fontsize=12)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("DL基线：调参vs不调参对比", fontsize=15, pad=12)
ax.set_ylim(0, 0.9)
ax.legend(fontsize=11)
ax.axhline(y=0.901, color=C["chronos"], linestyle=":", alpha=0.5, linewidth=1.5)
ax.text(3.2, 0.91, "Chronos-2=0.901", fontsize=9, color=C["chronos"])
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{bar.get_height():.3f}",
            ha="center", fontsize=9)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{bar.get_height():.3f}",
            ha="center", fontsize=9)
save(fig, "fig22_dl_tuning.png")

# ============================================================
# 图23: 方法对比雷达图（多方法，5维度）
# ============================================================
print("生成图23: 方法对比雷达图（多方法）")
ranking = ALL["corrected_ranking.json"]
c0_item = ranking[0]
c0_metrics = c0_item.get("metrics", {})
if not c0_metrics:
    c0_full = ALL["chronos_universal_gpu2_full.json"].get("combo_mae_lr5e-3", {})
    c0_metrics = c0_full.get("best_metrics", {})

tsfm = ALL["tsfm_comparison_gpu0.json"]
moirai = tsfm.get("Moirai_combo_mae_lr5e-3", {}).get("best_metrics", {})
moment = tsfm.get("MOMENT_combo_mae_lr5e-3", {}).get("best_metrics", {})
dl_tuned_all = {}
for jf in ["baseline_dl_tuned_gpu0.json", "baseline_dl_tuned_gpu1.json", "baseline_dl_tuned_gpu2.json"]:
    dl_tuned_all.update(ALL.get(jf, {}))
cnn = dl_tuned_all.get("CNN-AE", {}).get("best_metrics", {})
trad = ALL["baseline_traditional.json"]
knn = trad.get("knn", {}).get("best_metrics", {})

radar_all = {
    "Chronos-2": {"F1": c0_metrics.get("f1",0.890), "AUC": c0_metrics.get("auc_late",0.986),
                  "准确率": c0_metrics.get("acc",0.853), "1-FPR": 1-c0_metrics.get("fpr",0.129),
                  "精确率": c0_metrics.get("prec",0.940)},
    "Moirai": {"F1": moirai.get("f1",0), "AUC": moirai.get("auc_late",0),
               "准确率": moirai.get("acc",0), "1-FPR": 1-moirai.get("fpr",0), "精确率": moirai.get("prec",0)},
    "MOMENT": {"F1": moment.get("f1",0), "AUC": moment.get("auc_late",0),
               "准确率": moment.get("acc",0), "1-FPR": 1-moment.get("fpr",0), "精确率": moment.get("prec",0)},
    "CNN-AE": {"F1": cnn.get("f1",0), "AUC": cnn.get("auc_late",0),
               "准确率": cnn.get("acc",0), "1-FPR": 1-cnn.get("fpr",0), "精确率": cnn.get("prec",0)},
    "KNN": {"F1": knn.get("f1",0), "AUC": knn.get("auc_late",0),
            "准确率": knn.get("acc",0), "1-FPR": 1-knn.get("fpr",0), "精确率": knn.get("prec",0)},
}
cats = ["F1", "AUC", "准确率", "1-FPR", "精确率"]
N = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
radar_colors = {"Chronos-2": C["chronos"], "Moirai": C["moirai"], "MOMENT": C["moment"],
                "CNN-AE": C["dl"], "KNN": C["trad"]}
for mname, mvals in radar_all.items():
    values = [mvals[c] for c in cats]
    values += values[:1]
    lw = 2.5 if mname == "Chronos-2" else 1.5
    ax.plot(angles, values, "o-", linewidth=lw, label=mname, color=radar_colors[mname], markersize=5)
    if mname == "Chronos-2":
        ax.fill(angles, values, alpha=0.15, color=radar_colors[mname])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(cats, fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title("全方法雷达图对比（5维度）", fontsize=15, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)
save(fig, "fig23_all_methods_radar.png")

# ============================================================
# 图24: 消融实验多维度雷达图
# ============================================================
print("生成图24: 消融雷达图")
abl = ALL["ablation_gpu0.json"]
abl_map = {"ablation_full":"完整方案","ablation_noVAE":"去VAE","ablation_noFiLM":"去FiLM",
           "ablation_restoreIN":"加回IN","ablation_noRecon":"去Recon"}
abl_radar = {}
for key, label in abl_map.items():
    if key in abl:
        m = abl[key].get("best_metrics", {})
        abl_radar[label] = {"F1": m.get("f1",0), "AUC": m.get("auc_late",0),
                            "准确率": m.get("acc",0), "1-FPR": 1-m.get("fpr",0)}
cats_abl = ["F1", "AUC", "准确率", "1-FPR"]
N_abl = len(cats_abl)
angles_abl = np.linspace(0, 2*np.pi, N_abl, endpoint=False).tolist()
angles_abl += angles_abl[:1]
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
abl_colors = [C["chronos"], C["moirai"], C["moment"], C["moment"], C["cross"]]
for i, (label, mvals) in enumerate(abl_radar.items()):
    values = [mvals[c] for c in cats_abl]
    values += values[:1]
    lw = 2.5 if label == "完整方案" else 1.5
    ax.plot(angles_abl, values, "o-", linewidth=lw, label=label, color=abl_colors[i], markersize=5)
    if label == "完整方案":
        ax.fill(angles_abl, values, alpha=0.15, color=abl_colors[i])
ax.set_xticks(angles_abl[:-1])
ax.set_xticklabels(cats_abl, fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title("消融实验雷达图对比（4维度）", fontsize=15, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=10)
save(fig, "fig24_ablation_radar.png")

print(f"\n补充图表已生成: {FIG_DIR}")
print(f"共生成6张补充图表(图19-24)")
