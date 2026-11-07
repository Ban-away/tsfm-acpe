# -*- coding: utf-8 -*-
"""
论文图表生成脚本 V2 —— 从实验数据生成15类专业图表。
参考顶刊风格：白底+细网格+专业配色+高DPI+清晰标注。
"""
import sys, io, os, json
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---- 字体与全局样式 ----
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
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

# ---- 配色方案（学术风格）----
C = {
    "chronos": "#1565C0",   # 深蓝 - 本文方法
    "moirai":  "#EF6C00",   # 深橙
    "moment":  "#C62828",   # 深红
    "dl":      "#2E7D32",   # 深绿 - DL基线
    "trad":    "#757575",   # 灰  - 传统基线
    "ablation":"#6D4C41",   # 棕  - 消融
    "cross":   "#00838F",   # 青蓝 - 跨数据集
    "highlight":"#AD1457",  # 粉红 - 强调
    "good":    "#2E7D32",   # 绿  - 正向
    "bad":     "#C62828",   # 红  - 负向
}

DATA_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\all_experiment_data.json"
SEED_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\seed_results_9seeds.json"
FIG_DIR   = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH, encoding="utf-8") as f:
    ALL = json.load(f)
with open(SEED_PATH, encoding="utf-8") as f:
    SEEDS = json.load(f)

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  [OK] {name}")

def add_value_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=8, horizontal=False):
    for bar in bars:
        if horizontal:
            w = bar.get_width()
            ax.text(w + offset, bar.get_y() + bar.get_height()/2, fmt.format(w),
                    va="center", ha="left", fontsize=fontsize)
        else:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + offset, fmt.format(h),
                    ha="center", va="bottom", fontsize=fontsize)

# ============================================================
# 准备统一数据
# ============================================================
ranking = ALL["corrected_ranking.json"]
abl = ALL["ablation_gpu0.json"]
tsfm = ALL["tsfm_comparison_gpu0.json"]
dd = ALL["detection_delay.json"]

# Chronos-2 C0 (seed=42) 的指标 (from corrected_ranking #1)
c0_item = ranking[0]  # combo_mae_lr5e-3
c0_comp = c0_item["composite_5"]
c0_metrics = c0_item.get("metrics", {})
# 如果metrics为空，从chronos_universal_gpu2_full取
if not c0_metrics:
    c0_full = ALL["chronos_universal_gpu2_full.json"].get("combo_mae_lr5e-3", {})
    c0_metrics = c0_full.get("best_metrics", {})

# Moirai / MOMENT
moirai = tsfm.get("Moirai_combo_mae_lr5e-3", {}).get("best_metrics", {})
moment = tsfm.get("MOMENT_combo_mae_lr5e-3", {}).get("best_metrics", {})

# 传统基线 (不调参版, baseline_traditional.json)
trad = ALL["baseline_traditional.json"]
# DL基线 (调参EP=300)
dl_tuned = {}
for jf in ["baseline_dl_tuned_gpu0.json", "baseline_dl_tuned_gpu1.json", "baseline_dl_tuned_gpu2.json"]:
    dl_tuned.update(ALL.get(jf, {}))

# 跨数据集
cross_nc = {}
for jf in ["cross_dataset_gpu0.json", "cross_dataset_gpu1.json", "cross_dataset_gpu2.json"]:
    cross_nc.update(ALL.get(jf, {}))
cross_full = ALL.get("cross_full_gpu2.json", {})

# 留出集
holdout = ALL["holdout_u20_gpu0.json"]

# WARMUP
warmup = ALL["warmup_gpu0.json"]

# ============================================================
# 图1: 方法对比总览（水平条形图，按得分排序）
# ============================================================
print("生成图1: 方法对比总览")
entries = []
entries.append(("Chronos-2 (本文)", c0_comp, C["chronos"]))
entries.append(("Moirai", tsfm.get("Moirai_combo_mae_lr5e-3",{}).get("best_composite",0.829), C["moirai"]))
entries.append(("MOMENT", tsfm.get("MOMENT_combo_mae_lr5e-3",{}).get("best_composite",0.710), C["moment"]))
# DL基线调参
for name in ["CNN-AE", "LSTM-VAE", "LSTM-AE", "MLP-AE"]:
    for k, v in dl_tuned.items():
        if name in k and "best_composite" in v:
            entries.append((name, v["best_composite"], C["dl"]))
            break
# 传统基线
trad_order = ["knn", "dbscan", "lof", "iqr", "z_score", "isolation_forest", "ocsvm"]
trad_labels = {"knn":"KNN", "dbscan":"DBSCAN", "lof":"LOF", "iqr":"IQR",
               "z_score":"Z-score", "isolation_forest":"IForest", "ocsvm":"OCSVM"}
for key in trad_order:
    if key in trad:
        v = trad[key]
        entries.append((trad_labels[key], v.get("best_composite", 0), C["trad"]))

entries.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(10, 8))
names = [e[0] for e in entries]
scores = [e[1] for e in entries]
colors = [e[2] for e in entries]
bars = ax.barh(names, scores, color=colors, edgecolor="black", linewidth=0.5, height=0.7)
ax.set_xlabel("综合得分", fontsize=13)
ax.set_title("方法对比总览（综合得分降序）", fontsize=15, pad=12)
ax.set_xlim(0.4, 1.0)
ax.axvline(x=c0_comp, color=C["chronos"], linestyle=":", alpha=0.4, linewidth=1)
add_value_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=9, horizontal=True)
save(fig, "fig01_method_overview.png")

# ============================================================
# 图2: 方法多指标对比（分组条形图）
# ============================================================
print("生成图2: 方法多指标对比")
methods_multi = {
    "Chronos-2": {"F1": c0_metrics.get("f1",0.890), "AUC_late": c0_metrics.get("auc_late",0.986),
                  "AUC_full": c0_metrics.get("auc_full",0.904), "acc": c0_metrics.get("acc",0.853),
                  "1-FPR": 1-c0_metrics.get("fpr",0.129)},
    "Moirai": {"F1": moirai.get("f1",0), "AUC_late": moirai.get("auc_late",0),
               "AUC_full": moirai.get("auc_full",0), "acc": moirai.get("acc",0),
               "1-FPR": 1-moirai.get("fpr",0)},
    "MOMENT": {"F1": moment.get("f1",0), "AUC_late": moment.get("auc_late",0),
               "AUC_full": moment.get("auc_full",0), "acc": moment.get("acc",0),
               "1-FPR": 1-moment.get("fpr",0)},
}
# CNN-AE
cnn = dl_tuned.get("CNN-AE", {}).get("best_metrics", {})
methods_multi["CNN-AE"] = {"F1": cnn.get("f1",0), "AUC_late": cnn.get("auc_late",0),
                           "AUC_full": cnn.get("auc_full",0), "acc": cnn.get("acc",0),
                           "1-FPR": 1-cnn.get("fpr",0)}
# KNN
knn = trad.get("knn", {}).get("best_metrics", {})
methods_multi["KNN"] = {"F1": knn.get("f1",0), "AUC_late": knn.get("auc_late",0),
                        "AUC_full": knn.get("auc_full",0), "acc": knn.get("acc",0),
                        "1-FPR": 1-knn.get("fpr",0)}

metrics_list = ["F1", "AUC_late", "AUC_full", "acc", "1-FPR"]
m_names = list(methods_multi.keys())
m_colors = [C["chronos"], C["moirai"], C["moment"], C["dl"], C["trad"]]
x = np.arange(len(metrics_list))
width = 0.15
fig, ax = plt.subplots(figsize=(12, 6))
for i, (mname, mvals) in enumerate(methods_multi.items()):
    vals = [mvals.get(m, 0) for m in metrics_list]
    offset = (i - len(m_names)/2 + 0.5) * width
    bars = ax.bar(x + offset, vals, width, label=mname, color=m_colors[i],
                  edgecolor="black", linewidth=0.4)
ax.set_xticks(x)
ax.set_xticklabels(metrics_list, fontsize=12)
ax.set_ylabel("分数", fontsize=13)
ax.set_title("方法多指标对比", fontsize=15, pad=12)
ax.set_ylim(0, 1.1)
ax.legend(fontsize=10, loc="upper right")
save(fig, "fig02_multi_metric_comparison.png")

# ============================================================
# 图3: 消融实验（条形图 + 差异标注）
# ============================================================
print("生成图3: 消融实验")
abl_names_map = {
    "ablation_full": "完整方案\n(Full)",
    "ablation_noVAE": "去VAE\n(-VAE)",
    "ablation_noFiLM": "去FiLM\n(-FiLM)",
    "ablation_restoreIN": "恢复InstanceNorm\n(+IN)",
    "ablation_noRecon": "预测替代重构\n(-Recon)",
}
abl_items = []
for key, label in abl_names_map.items():
    if key in abl:
        v = abl[key]
        comp = v.get("best_composite", 0)
        abl_items.append((label, comp, key))
# 按原始顺序
abl_items_sorted = []
for key in ["ablation_full", "ablation_noVAE", "ablation_noFiLM", "ablation_restoreIN", "ablation_noRecon"]:
    for label, comp, k in abl_items:
        if k == key:
            abl_items_sorted.append((label, comp))
            break

fig, ax = plt.subplots(figsize=(9, 5.5))
labels = [x[0] for x in abl_items_sorted]
scores = [x[1] for x in abl_items_sorted]
bar_colors = [C["chronos"]] + [C["ablation"]]*4
bars = ax.bar(labels, scores, color=bar_colors, edgecolor="black", linewidth=0.6, width=0.6)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("消融实验（以完整方案为基准）", fontsize=15, pad=12)
ax.set_ylim(0.65, 0.92)
add_value_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=11)
# 差异标注
full_score = scores[0] if scores else 0
for i in range(1, len(scores)):
    diff = scores[i] - full_score
    color = C["good"] if diff > 0 else C["bad"]
    sign = "+" if diff >= 0 else ""
    ax.annotate(f"{sign}{diff:.3f}", xy=(i, scores[i] - 0.015),
                ha="center", fontsize=10, color=color, fontweight="bold")
save(fig, "fig03_ablation.png")

# ============================================================
# 图4: 种子稳定性（箱线图 + 散点）
# ============================================================
print("生成图4: 种子稳定性")
seed_comps = [v["composite"] for v in SEEDS.values()]
seed_f1s = [v["f1"] for v in SEEDS.values()]
seed_aucs = [v["auc_late"] for v in SEEDS.values()]
seed_labels = [int(s) for s in SEEDS.keys()]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
for ax, vals, title, ylabel in zip(axes,
        [seed_comps, seed_f1s, seed_aucs],
        ["综合得分", "F1", "AUC_late"],
        ["综合得分", "F1", "AUC_late"]):
    bp = ax.boxplot([vals], tick_labels=["C0"], patch_artist=True, widths=0.5,
                    boxprops=dict(facecolor=C["chronos"], alpha=0.4),
                    medianprops=dict(color="black", linewidth=2))
    ax.scatter(np.ones(len(vals)), vals, color=C["highlight"], zorder=5, s=40, edgecolor="black")
    for i, v in enumerate(vals):
        ax.annotate(f"s{seed_labels[i]}", xy=(1.02, v), fontsize=7, va="center")
    mean_v = np.mean(vals); std_v = np.std(vals)
    ax.axhline(y=mean_v, color="blue", linestyle="--", alpha=0.5)
    ax.text(1.35, mean_v, f"μ={mean_v:.3f}\nσ={std_v:.3f}", fontsize=9, color="blue", va="center")
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)
plt.suptitle("C0配置 9种子稳定性验证", fontsize=15, y=1.02)
save(fig, "fig04_seed_stability.png")

# ============================================================
# 图5: 跨数据集泛化（N-CMAPSS 8子集 + 留出集）
# ============================================================
print("生成图5: 跨数据集泛化")
cross_items = []
for k, v in cross_nc.items():
    ds = k.replace("cross_", "")
    cross_items.append((ds, v.get("best_composite", 0)))
# 添加留出集
cross_items.append(("u20(留出)", holdout.get("best_composite", 0)))
# 添加DS02基准(C0)
cross_items.append(("DS02(训练)", c0_comp))
cross_items.sort(key=lambda x: x[1], reverse=True)

fig, ax = plt.subplots(figsize=(11, 5.5))
names = [x[0] for x in cross_items]
scores = [x[1] for x in cross_items]
colors = []
for n in names:
    if "DS02" in n:
        colors.append(C["chronos"])
    elif "u20" in n:
        colors.append(C["highlight"])
    else:
        colors.append(C["cross"])
bars = ax.bar(names, scores, color=colors, edgecolor="black", linewidth=0.5)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("跨数据集泛化能力（N-CMAPSS子集 + 留出集）", fontsize=15, pad=12)
ax.set_ylim(0.7, 0.95)
ax.axhline(y=c0_comp, color=C["chronos"], linestyle=":", alpha=0.4, label=f"DS02基准={c0_comp:.3f}")
ax.legend(fontsize=10)
plt.xticks(rotation=30, ha="right")
add_value_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=9)
save(fig, "fig05_cross_dataset_ncmapss.png")

# ============================================================
# 图6: 基座模型雷达图
# ============================================================
print("生成图6: 基座模型雷达图")
radar_models = {
    "Chronos-2": {"F1": c0_metrics.get("f1",0.890), "AUC": c0_metrics.get("auc_late",0.986),
                  "准确率": c0_metrics.get("acc",0.853), "精确率": c0_metrics.get("prec",0.940),
                  "召回率": c0_metrics.get("rec",0.845)},
    "Moirai": {"F1": moirai.get("f1",0), "AUC": moirai.get("auc_late",0),
               "准确率": moirai.get("acc",0), "精确率": moirai.get("prec",0),
               "召回率": moirai.get("rec",0)},
    "MOMENT": {"F1": moment.get("f1",0), "AUC": moment.get("auc_late",0),
               "准确率": moment.get("acc",0), "精确率": moment.get("prec",0),
               "召回率": moment.get("rec",0)},
}
cats = ["F1", "AUC", "准确率", "精确率", "召回率"]
N = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
radar_colors = {"Chronos-2": C["chronos"], "Moirai": C["moirai"], "MOMENT": C["moment"]}
for mname, mvals in radar_models.items():
    values = [mvals[c] for c in cats]
    values += values[:1]
    ax.plot(angles, values, "o-", linewidth=2, label=mname, color=radar_colors[mname], markersize=6)
    ax.fill(angles, values, alpha=0.15, color=radar_colors[mname])
ax.set_xticks(angles[:-1])
ax.set_xticklabels(cats, fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title("基座模型多维度对比", fontsize=15, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=11)
save(fig, "fig06_basemodel_radar.png")

# ============================================================
# 图7: 检测延迟时间序列（4机组异常分数曲线）
# ============================================================
print("生成图7: 检测延迟时间序列")
thr = dd.get("threshold", 0)
us = dd.get("unit_scores", {})
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()
for i, (u, ud) in enumerate(us.items()):
    if i >= 4: break
    scores = np.array(ud["scores"])
    wt = np.array(ud["wt"])
    t_s = ud["t_s"]
    ax = axes[i]
    # 归一化分数便于显示
    scores_norm = scores / (thr * 5)  # 相对于阈值的倍数
    ax.plot(wt, scores_norm, color=C["chronos"], linewidth=0.8, alpha=0.8)
    ax.axhline(y=1.0, color=C["bad"], linestyle="--", linewidth=1, label=f"阈值(×{thr:.4f})")
    ax.axvline(x=t_s, color=C["good"], linestyle="-", linewidth=2, alpha=0.7, label="退化起始")
    ax.set_title(f"机组 u{u}", fontsize=12)
    ax.set_xlabel("时间步")
    ax.set_ylabel("异常分数(归一化)")
    ax.legend(fontsize=8, loc="upper left")
    # 标注退化前后区域
    ax.axvspan(wt[0], t_s, alpha=0.05, color="green")
    ax.axvspan(t_s, wt[-1], alpha=0.05, color="red")
plt.suptitle("检测延迟：异常分数时间序列（C0, P99阈值）", fontsize=15, y=1.01)
save(fig, "fig07_detection_delay_timeseries.png")

# ============================================================
# 图8: 检测延迟 k值敏感性
# ============================================================
print("生成图8: 检测延迟k值敏感性")
delays = dd.get("delays", {})
k_vals = []
mean_delays = []
n_alerts = []
for k, d in delays.items():
    k_vals.append(k)
    mean_delays.append(d.get("mean_delay", 0))
    n_alerts.append(d.get("n_alert", 0))
fig, ax1 = plt.subplots(figsize=(8, 5))
bars = ax1.bar(k_vals, mean_delays, color=C["cross"], edgecolor="black", width=0.5, alpha=0.7)
ax1.set_xlabel("连续告警步数 k", fontsize=13)
ax1.set_ylabel("平均检测延迟（时间步）", fontsize=13, color=C["cross"])
ax1.tick_params(axis="y", labelcolor=C["cross"])
add_value_labels(ax1, bars, fmt="{:.0f}", offset=2000, fontsize=10)
ax2 = ax1.twinx()
ax2.plot(k_vals, n_alerts, "o-", color=C["bad"], linewidth=2, markersize=8, label="告警机组数")
ax2.set_ylabel("告警机组数（/4）", fontsize=13, color=C["bad"])
ax2.tick_params(axis="y", labelcolor=C["bad"])
ax2.set_ylim(0, 5)
ax2.legend(fontsize=10, loc="upper right")
ax1.set_title("检测延迟 vs 连续告警步数k", fontsize=15, pad=12)
save(fig, "fig08_detection_delay_k.png")

# ============================================================
# 图9: 单变量调参热力图
# ============================================================
print("生成图9: 单变量调参热力图")
# 从ranking提取单变量
single_vars = {}
for item in ranking:
    name = item["name"]
    score = item.get("composite_5", 0)
    # 跳过combo和C0开头
    if name.startswith("combo_") or name.startswith("C0_") or name.startswith("C5_"):
        continue
    # 识别单变量前缀
    prefixes = ["EP_", "W_", "STR_", "latent_", "beta_", "wd_", "lr_head_", "lr_enc_",
                "grad_clip_", "loss_", "freeze_", "kl_anneal_"]
    matched = False
    for prefix in prefixes:
        if name.startswith(prefix):
            var = prefix.rstrip("_")
            val = name[len(prefix):]
            single_vars.setdefault(var, {})[val] = score
            matched = True
            break
    if not matched and name in ["loss_mae", "loss_huber", "loss_mse"]:
        var = "loss"
        val = name.replace("loss_", "")
        single_vars.setdefault(var, {})[val] = score

if single_vars:
    var_names = list(single_vars.keys())
    all_vals = set()
    for v in single_vars.values():
        all_vals.update(v.keys())
    all_vals = sorted(all_vals, key=lambda x: (len(x), x))
    matrix = np.full((len(var_names), len(all_vals)), np.nan)
    for i, var in enumerate(var_names):
        for j, val in enumerate(all_vals):
            if val in single_vars[var]:
                matrix[i, j] = single_vars[var][val]
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0.6, vmax=0.92)
    ax.set_xticks(range(len(all_vals)))
    ax.set_xticklabels(all_vals, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(var_names)))
    ax.set_yticklabels(var_names, fontsize=10)
    ax.set_title("单变量调参热力图（综合得分）", fontsize=15, pad=12)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("综合得分", fontsize=11)
    # 标注数值
    for i in range(len(var_names)):
        for j in range(len(all_vals)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=7,
                        color="black" if matrix[i,j] > 0.75 else "white")
    save(fig, "fig09_singlevar_heatmap.png")

# ============================================================
# 图10: EP饱和效应
# ============================================================
print("生成图10: EP饱和效应")
ep_scores = {}
ep_crash = None  # EP_400单独(seed=42崩溃)
# EP=300 -> C0
ep_scores[300] = c0_comp
# EP=400 -> combo_EP400_lr5e-3
for item in ranking:
    if item["name"] == "combo_EP400_lr5e-3":
        ep_scores[400] = item["composite_5"]
    if item["name"] == "EP_500":
        ep_scores[500] = item["composite_5"]
    if item["name"] == "EP_400":
        ep_crash = item["composite_5"]

fig, ax = plt.subplots(figsize=(7, 5))
eps = sorted([e for e in ep_scores.keys()])
scores_ep = [ep_scores[e] for e in eps]
ax.plot(eps, scores_ep, "o-", color=C["chronos"], linewidth=2.5, markersize=10, zorder=5)
# 标注崩溃点
if ep_crash is not None:
    ax.scatter([400], [ep_crash], color=C["bad"], marker="x", s=120, zorder=6,
               label=f"EP_400默认参数(seed42崩溃={ep_crash:.3f})")
ax.set_xlabel("训练轮数 (EP)", fontsize=13)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("EP饱和效应", fontsize=15, pad=12)
ax.set_ylim(0.6, 0.95)
for e, s in zip(eps, scores_ep):
    ax.annotate(f"{s:.3f}", xy=(e, s), xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=11, fontweight="bold")
ax.axhline(y=0.89, color="gray", linestyle=":", alpha=0.3)
if len(eps) >= 3:
    ax.annotate("饱和区间", xy=(350, 0.91), fontsize=10, color="gray")
save(fig, "fig10_ep_saturation.png")

# ============================================================
# 图11: Top 10配置排名
# ============================================================
print("生成图11: Top 10配置排名")
top10 = ranking[:10]
fig, ax = plt.subplots(figsize=(10, 6))
names = [item["name"][:35] for item in top10]
scores = [item.get("composite_5", 0) for item in top10]
colors = [C["chronos"] if i == 0 else C["dl"] if "combo" in item["name"] else C["cross"] for i, item in enumerate(top10)]
bars = ax.barh(names[::-1], scores[::-1], color=colors[::-1], edgecolor="black", linewidth=0.5)
ax.set_xlabel("综合得分", fontsize=13)
ax.set_title("Top 10 配置排名（5指标综合得分）", fontsize=15, pad=12)
ax.set_xlim(0.88, 0.91)
add_value_labels(ax, bars, fmt="{:.4f}", offset=0.0005, fontsize=9, horizontal=True)
save(fig, "fig11_top10_ranking.png")

# ============================================================
# 图12: F1 vs FPR Pareto散点图
# ============================================================
print("生成图12: F1-FPR Pareto散点图")
points = []
points.append(("Chronos-2", c0_metrics.get("f1",0.890), c0_metrics.get("fpr",0.129), C["chronos"], 150))
points.append(("Moirai", moirai.get("f1",0), moirai.get("fpr",0), C["moirai"], 80))
points.append(("MOMENT", moment.get("f1",0), moment.get("fpr",0), C["moment"], 80))
# DL
for name in ["CNN-AE", "LSTM-VAE", "LSTM-AE", "MLP-AE"]:
    for k, v in dl_tuned.items():
        if name in k and "best_metrics" in v:
            m = v["best_metrics"]
            points.append((name, m.get("f1",0), m.get("fpr",0), C["dl"], 60))
            break
# 传统
for key, label in [("knn","KNN"), ("lof","LOF"), ("dbscan","DBSCAN")]:
    if key in trad:
        m = trad[key].get("best_metrics", {})
        points.append((label, m.get("f1",0), m.get("fpr",0), C["trad"], 60))

fig, ax = plt.subplots(figsize=(9, 7))
for name, f1, fpr, color, size in points:
    ax.scatter(fpr, f1, color=color, s=size, edgecolor="black", zorder=5, linewidth=0.8)
    ax.annotate(name, xy=(fpr, f1), xytext=(7, 5), textcoords="offset points", fontsize=9)
# 标注Pareto前沿方向
ax.annotate("", xy=(0.0, 1.0), xytext=(0.3, 0.5),
            arrowprops=dict(arrowstyle="->", color="green", lw=2))
ax.text(0.15, 0.95, "Pareto最优方向", fontsize=10, color="green")
ax.set_xlabel("误报率 (FPR)", fontsize=13)
ax.set_ylabel("F1", fontsize=13)
ax.set_title("F1 vs FPR Pareto前沿（左上=最优）", fontsize=15, pad=12)
ax.set_xlim(-0.02, 0.35)
ax.set_ylim(0, 1.0)
save(fig, "fig12_f1_fpr_pareto.png")

# ============================================================
# 图13: WARMUP对比
# ============================================================
print("生成图13: WARMUP对比")
wu_items = [("C0(无warmup)", c0_comp, C["chronos"])]
for k, v in warmup.items():
    # k格式: warmup_10_seed42
    w = k.split("_")[1] if "_" in k else "?"
    comp = v.get("best_composite", 0) if isinstance(v, dict) else 0
    wu_items.append((f"WARMUP={w}", comp, C["ablation"]))
fig, ax = plt.subplots(figsize=(7, 5))
names = [x[0] for x in wu_items]
scores = [x[1] for x in wu_items]
colors = [x[2] for x in wu_items]
bars = ax.bar(names, scores, color=colors, edgecolor="black", width=0.5)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("Warmup策略对比", fontsize=15, pad=12)
ax.set_ylim(0.8, 0.92)
add_value_labels(ax, bars, fmt="{:.4f}", offset=0.002, fontsize=11)
# 差异
for i in range(1, len(scores)):
    diff = scores[i] - scores[0]
    color = C["good"] if diff > 0 else C["bad"]
    ax.annotate(f"{diff:+.4f}", xy=(i, scores[i] - 0.01), ha="center", fontsize=10, color=color, fontweight="bold")
save(fig, "fig13_warmup_comparison.png")

# ============================================================
# 图14: C-MAPSS跨数据集（full vs noFiLM对比）
# ============================================================
print("生成图14: C-MAPSS full vs noFiLM")
cm_items = []
for k, v in cross_full.items():
    ds = v.get("dataset", k.replace("cross_full_", ""))
    full_comp = v.get("full", {}).get("composite", 0)
    nofilm_comp = v.get("noFiLM", {}).get("composite", 0)
    cm_items.append((ds, full_comp, nofilm_comp))
if cm_items:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cm_items))
    width = 0.35
    full_scores = [x[1] for x in cm_items]
    nofilm_scores = [x[2] for x in cm_items]
    bars1 = ax.bar(x - width/2, full_scores, width, label="Full(含FiLM)", color=C["chronos"], edgecolor="black")
    bars2 = ax.bar(x + width/2, nofilm_scores, width, label="noFiLM(去FiLM)", color=C["moirai"], edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels([x[0] for x in cm_items], fontsize=12)
    ax.set_ylabel("综合得分", fontsize=13)
    ax.set_title("C-MAPSS跨数据集：FiLM模块贡献分析", fontsize=15, pad=12)
    ax.set_ylim(0, 0.7)
    ax.legend(fontsize=11)
    add_value_labels(ax, bars1, fmt="{:.3f}", offset=0.01, fontsize=9)
    add_value_labels(ax, bars2, fmt="{:.3f}", offset=0.01, fontsize=9)
    save(fig, "fig14_cmapss_film.png")

# ============================================================
# 图15: 综合得分构成分解（堆叠/分解图）
# ============================================================
print("生成图15: 综合得分构成分解")
comp_methods = {
    "Chronos-2": (c0_metrics.get("auc_late",0.986), c0_metrics.get("auc_full",0.904),
                  c0_metrics.get("f1",0.890), c0_metrics.get("acc",0.853), 1-c0_metrics.get("fpr",0.129)),
    "Moirai": (moirai.get("auc_late",0), moirai.get("auc_full",0), moirai.get("f1",0),
               moirai.get("acc",0), 1-moirai.get("fpr",0)),
    "MOMENT": (moment.get("auc_late",0), moment.get("auc_full",0), moment.get("f1",0),
               moment.get("acc",0), 1-moirai.get("fpr",0)),
    "CNN-AE": (cnn.get("auc_late",0), cnn.get("auc_full",0), cnn.get("f1",0),
               cnn.get("acc",0), 1-cnn.get("fpr",0)),
    "KNN": (knn.get("auc_late",0), knn.get("auc_full",0), knn.get("f1",0),
            knn.get("acc",0), 1-knn.get("fpr",0)),
}
comp_names = list(comp_methods.keys())
comp_colors_list = [C["chronos"], C["moirai"], C["moment"], C["dl"], C["trad"]]
metrics_names = ["AUC_late", "AUC_full", "F1", "准确率", "1-FPR"]
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(comp_names))
width = 0.15
for i, mname in enumerate(metrics_names):
    vals = [comp_methods[n][i] for n in comp_names]
    offset = (i - 2) * width
    ax.bar(x + offset, vals, width, label=mname)
ax.set_xticks(x)
ax.set_xticklabels(comp_names, fontsize=12)
ax.set_ylabel("指标值", fontsize=13)
ax.set_title("综合得分构成分解（5个指标分别对比）", fontsize=15, pad=12)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=10, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
save(fig, "fig15_score_decomposition.png")

# ============================================================
# 图16: 消融多指标对比（分组条形图）
# ============================================================
print("生成图16: 消融多指标对比")
abl_multi = {}
for key, label in abl_names_map.items():
    if key in abl:
        m = abl[key].get("best_metrics", {})
        abl_multi[label.replace("\n","")] = {
            "F1": m.get("f1",0), "AUC": m.get("auc_late",0),
            "acc": m.get("acc",0), "1-FPR": 1-m.get("fpr",0)
        }
if abl_multi:
    abl_names_list = list(abl_multi.keys())
    abl_metrics = ["F1", "AUC", "acc", "1-FPR"]
    x = np.arange(len(abl_names_list))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 6))
    abl_colors = [C["chronos"], C["moirai"], C["cross"], C["highlight"]]
    for i, mname in enumerate(abl_metrics):
        vals = [abl_multi[n][mname] for n in abl_names_list]
        ax.bar(x + (i-1.5)*width, vals, width, label=mname, color=abl_colors[i], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(abl_names_list, fontsize=11)
    ax.set_ylabel("指标值", fontsize=13)
    ax.set_title("消融实验多指标对比", fontsize=15, pad=12)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10, ncol=4)
    save(fig, "fig16_ablation_multi_metric.png")

# ============================================================
# 图17: 留出集 vs 测试集对比
# ============================================================
print("生成图17: 留出集 vs 测试集")
holdout_metrics = holdout.get("best_metrics", {})
fig, ax = plt.subplots(figsize=(8, 5))
metrics_compare = ["F1", "AUC_late", "AUC_full", "acc", "1-FPR"]
test_vals = [c0_metrics.get("f1",0), c0_metrics.get("auc_late",0), c0_metrics.get("auc_full",0),
             c0_metrics.get("acc",0), 1-c0_metrics.get("fpr",0)]
holdout_vals = [holdout_metrics.get("f1",0), holdout_metrics.get("auc_late",0),
                holdout_metrics.get("auc_full",0), holdout_metrics.get("acc",0),
                1-holdout_metrics.get("fpr",0)]
x = np.arange(len(metrics_compare))
width = 0.35
bars1 = ax.bar(x - width/2, test_vals, width, label="测试集(DS02)", color=C["chronos"], edgecolor="black")
bars2 = ax.bar(x + width/2, holdout_vals, width, label="留出集(u20)", color=C["highlight"], edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels(metrics_compare, fontsize=12)
ax.set_ylabel("指标值", fontsize=13)
ax.set_title("测试集 vs 留出集泛化能力", fontsize=15, pad=12)
ax.set_ylim(0, 1.1)
ax.legend(fontsize=11)
add_value_labels(ax, bars1, fmt="{:.3f}", offset=0.01, fontsize=8)
add_value_labels(ax, bars2, fmt="{:.3f}", offset=0.01, fontsize=8)
save(fig, "fig17_test_vs_holdout.png")

# ============================================================
# 图18: 基座模型综合得分对比条形图
# ============================================================
print("生成图18: 基座模型综合得分")
bs_models = [
    ("Chronos-2\n(预测式)", c0_comp, C["chronos"]),
    ("Moirai\n(掩码重构)", tsfm.get("Moirai_combo_mae_lr5e-3",{}).get("best_composite",0.829), C["moirai"]),
    ("MOMENT\n(掩码重构)", tsfm.get("MOMENT_combo_mae_lr5e-3",{}).get("best_composite",0.710), C["moment"]),
]
fig, ax = plt.subplots(figsize=(8, 5))
names = [x[0] for x in bs_models]
scores = [x[1] for x in bs_models]
colors = [x[2] for x in bs_models]
bars = ax.bar(names, scores, color=colors, edgecolor="black", width=0.5)
ax.set_ylabel("综合得分", fontsize=13)
ax.set_title("时序基础模型对比（统一框架, C0配置）", fontsize=15, pad=12)
ax.set_ylim(0.5, 1.0)
add_value_labels(ax, bars, fmt="{:.3f}", offset=0.005, fontsize=12)
# 标注差异
for i in range(1, len(scores)):
    diff = scores[i] - scores[0]
    ax.annotate(f"{diff:+.3f}", xy=(i, scores[i] - 0.03), ha="center", fontsize=11,
                color=C["bad"], fontweight="bold")
save(fig, "fig18_basemodel_bar.png")

print(f"\n全部图表已生成: {FIG_DIR}")
print(f"共18类图表")
