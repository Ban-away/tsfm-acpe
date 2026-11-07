# -*- coding: utf-8 -*-
"""
图表重新生成V3：用修复后数据（V3消融+P0缺口）重新生成全部图表。
新增：P0大模型驱动验证图、消融+P0综合对比图。
"""
import json, os, sys, numpy as np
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
     "dl":"#2E7D32","trad":"#757575","highlight":"#AD1457","cross":"#00838F",
     "good":"#2E7D32","bad":"#C62828","p0":"#6A1B9A"}

DATA_PATH = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据\all_experiment_data.json"
FIG_DIR = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH, encoding="utf-8") as f:
    ALL = json.load(f)

def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)
    print(f"  [OK] {name}")

def add_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=8, horizontal=False):
    for bar in bars:
        if horizontal:
            w = bar.get_width()
            ax.text(w + offset, bar.get_y() + bar.get_height()/2, fmt.format(w),
                    va="center", ha="left", fontsize=fontsize)
        else:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + offset, fmt.format(h),
                    ha="center", va="bottom", fontsize=fontsize)

# 准备数据
ranking = ALL.get("corrected_ranking.json", [])
abl = ALL.get("ablation_gpu0.json", {})  # 现在是V3数据
tsfm = ALL.get("tsfm_comparison_gpu0.json", {})
p0 = ALL.get("p0_gap_results.json", {})
trad = ALL.get("baseline_traditional.json", {})
dl_tuned = {}
for jf in ["baseline_dl_tuned_gpu0.json", "baseline_dl_tuned_gpu1.json", "baseline_dl_tuned_gpu2.json"]:
    dl_tuned.update(ALL.get(jf, {}))

c0_item = ranking[0] if ranking else {}
c0_comp = c0_item.get("composite_5", 0.901)
c0_metrics = c0_item.get("metrics", {})
if not c0_metrics:
    c0_full = ALL.get("chronos_universal_gpu2_full.json", {}).get("combo_mae_lr5e-3", {})
    c0_metrics = c0_full.get("best_metrics", {})

moirai = tsfm.get("Moirai_combo_mae_lr5e-3", {}).get("best_metrics", {})
moment = tsfm.get("MOMENT_combo_mae_lr5e-3", {}).get("best_metrics", {})

# ============================================================
# 图3: 消融实验（V3修复版）
# ============================================================
print("生成图3: 消融实验(V3)")
abl_map = {"full":"完整方案\n(Full)","noVAE":"去VAE\n(-VAE)","noFiLM":"去FiLM\n(-FiLM)",
           "restoreIN":"恢复InstanceNorm\n(+IN)","noRecon":"预测替代重构\n(-Recon)"}
abl_order = ["full","noVAE","noFiLM","restoreIN","noRecon"]
labels = [abl_map.get(k,k) for k in abl_order]
scores = [abl.get(k,{}).get("best_composite_5",0) for k in abl_order]
f1s = [abl.get(k,{}).get("best_metrics_5",{}).get("f1",0) for k in abl_order]

fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(labels, scores, color=[C["chronos"]]+[C["moirai"]]*4, edgecolor="black", width=0.6)
ax.set_ylabel("综合得分(5指标)", fontsize=13)
ax.set_title("消融实验（V3修复版, TN验证正确）", fontsize=15, pad=12)
ax.set_ylim(0.65, 0.95)
add_labels(ax, bars, fmt="{:.3f}", offset=0.003, fontsize=11)
full_score = scores[0]
for i in range(1, len(scores)):
    diff = scores[i] - full_score
    color = C["good"] if diff > 0 else C["bad"]
    ax.annotate(f"{diff:+.3f}", xy=(i, scores[i]-0.015), ha="center", fontsize=10, color=color, fontweight="bold")
save(fig, "fig03_ablation.png")

# ============================================================
# 图16: 消融多指标对比（V3）
# ============================================================
print("生成图16: 消融多指标(V3)")
abl_multi = {}
for k in abl_order:
    m = abl.get(k,{}).get("best_metrics_5",{})
    abl_multi[abl_map.get(k,k).replace("\n","")] = {"F1":m.get("f1",0),"AUC":m.get("auc_late",0),"acc":m.get("acc",0),"1-FPR":1-m.get("fpr",0)}
if abl_multi:
    names = list(abl_multi.keys())
    metrics = ["F1","AUC","acc","1-FPR"]
    x = np.arange(len(names)); width = 0.2
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [C["chronos"],C["moirai"],C["cross"],C["highlight"]]
    for i, mn in enumerate(metrics):
        vals = [abl_multi[n][mn] for n in names]
        ax.bar(x+(i-1.5)*width, vals, width, label=mn, color=colors[i], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("指标值", fontsize=13)
    ax.set_title("消融实验多指标对比（V3修复版）", fontsize=15, pad=12)
    ax.set_ylim(0, 1.1); ax.legend(fontsize=10, ncol=4)
    save(fig, "fig16_ablation_multi_metric.png")

# ============================================================
# 图24: 消融雷达图（V3）
# ============================================================
print("生成图24: 消融雷达图(V3)")
abl_radar = {}
for k in abl_order:
    m = abl.get(k,{}).get("best_metrics_5",{})
    abl_radar[abl_map.get(k,k).replace("\n","")] = {"F1":m.get("f1",0),"AUC":m.get("auc_late",0),"acc":m.get("acc",0),"1-FPR":1-m.get("fpr",0)}
cats = ["F1","AUC","acc","1-FPR"]
N = len(cats)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist(); angles += angles[:1]
fig, ax = plt.subplots(figsize=(7,7), subplot_kw=dict(polar=True))
abl_colors = [C["chronos"],C["moirai"],C["moment"],C["bad"],C["cross"]]
for i, (label, mvals) in enumerate(abl_radar.items()):
    vals = [mvals[c] for c in cats]; vals += vals[:1]
    lw = 2.5 if "Full" in label else 1.5
    ax.plot(angles, vals, "o-", linewidth=lw, label=label, color=abl_colors[i], markersize=5)
    if "Full" in label: ax.fill(angles, vals, alpha=0.15, color=abl_colors[i])
ax.set_xticks(angles[:-1]); ax.set_xticklabels(cats, fontsize=12)
ax.set_ylim(0, 1.0)
ax.set_title("消融实验雷达图（V3修复版）", fontsize=15, pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
save(fig, "fig24_ablation_radar.png")

# ============================================================
# 新图25: P0大模型驱动验证
# ============================================================
print("生成图25: P0大模型驱动验证")
p0_data = []
p0_data.append(("C0\n微调(预训练)", c0_comp, c0_metrics.get("f1",0.890), c0_metrics.get("auc_late",0.986), C["chronos"]))
for name, label in [("freeze_c0","freeze\n冻结(eval)"),("freeze_train_c0","freeze_train\n冻结(train)"),("random_init_c0","random_init\n随机初始化")]:
    v = p0.get(name, {})
    m5 = v.get("best_metrics_5", {})
    p0_data.append((label, v.get("best_composite_5",0), m5.get("f1",0), m5.get("auc_late",0), C["p0"]))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# 左图：综合得分
ax = axes[0]
names = [d[0] for d in p0_data]
scores = [d[1] for d in p0_data]
colors = [d[4] for d in p0_data]
bars = ax.bar(names, scores, color=colors, edgecolor="black", width=0.6)
ax.set_ylabel("综合得分(5指标)", fontsize=13)
ax.set_title("大模型驱动验证：综合得分", fontsize=14, pad=12)
ax.set_ylim(0.3, 1.0)
add_labels(ax, bars, fmt="{:.3f}", offset=0.01, fontsize=11)
# 标注差值
for i in range(1, len(scores)):
    diff = scores[i] - scores[0]
    ax.annotate(f"{diff:+.3f}", xy=(i, scores[i]-0.02), ha="center", fontsize=10, color=C["bad"])

# 右图：AUC对比
ax = axes[1]
aucs = [d[3] for d in p0_data]
bars = ax.bar(names, aucs, color=colors, edgecolor="black", width=0.6)
ax.set_ylabel("AUC(late)", fontsize=13)
ax.set_title("大模型驱动验证：AUC排序能力", fontsize=14, pad=12)
ax.set_ylim(0.3, 1.05)
ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5, label="随机=0.5")
add_labels(ax, bars, fmt="{:.3f}", offset=0.01, fontsize=11)
ax.legend(fontsize=10)
plt.suptitle("P0缺口实验：预训练 vs 冻结 vs 随机（C0协议, seed=42）", fontsize=15, y=1.02)
save(fig, "fig25_p0_finetune_vs_freeze_vs_random.png")

# ============================================================
# 新图26: 消融+P0综合对比图
# ============================================================
print("生成图26: 消融+P0综合对比")
all_exp = []
# 消融
for k in abl_order:
    v = abl.get(k, {})
    m5 = v.get("best_metrics_5", {})
    label = abl_map.get(k,k).replace("\n","")
    all_exp.append((f"消融:{label}", v.get("best_composite_5",0), m5.get("f1",0), C["chronos"] if k=="full" else C["moirai"]))
# P0
all_exp.append(("P0:C0微调", c0_comp, c0_metrics.get("f1",0.890), C["chronos"]))
for name, label in [("freeze_c0","P0:freeze"),("freeze_train_c0","P0:freeze_train"),("random_init_c0","P0:random_init")]:
    v = p0.get(name,{})
    m5 = v.get("best_metrics_5",{})
    all_exp.append((label, v.get("best_composite_5",0), m5.get("f1",0), C["p0"]))
# 基线
for name, v in trad.items():
    m = v.get("best_metrics",{})
    all_exp.append((f"传统:{name}", v.get("best_composite",0), m.get("f1",0), C["trad"]))
for name, v in dl_tuned.items():
    m = v.get("best_metrics",{})
    all_exp.append((f"DL:{name}", v.get("best_composite",0), m.get("f1",0), C["dl"]))
all_exp.append(("基座:Moirai", tsfm.get("Moirai_combo_mae_lr5e-3",{}).get("best_composite",0), moirai.get("f1",0), C["moirai"]))
all_exp.append(("基座:MOMENT", tsfm.get("MOMENT_combo_mae_lr5e-3",{}).get("best_composite",0), moment.get("f1",0), C["moment"]))

all_exp.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(12, 9))
names = [e[0] for e in all_exp]
scores = [e[1] for e in all_exp]
f1_vals = [e[2] for e in all_exp]
colors = [e[3] for e in all_exp]
y = np.arange(len(names))
bars = ax.barh(y, scores, color=colors, edgecolor="black", height=0.7)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
ax.set_xlabel("综合得分", fontsize=13)
ax.set_title("全部实验综合对比（V3修复版）", fontsize=15, pad=12)
ax.set_xlim(0.3, 1.0)
for bar, score, f1 in zip(bars, scores, f1_vals):
    ax.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
            f"{score:.3f}(F1={f1:.3f})", va="center", fontsize=7)
save(fig, "fig26_all_experiments_comparison.png")

# ============================================================
# 新图27: F1-FPR散点图（含P0实验）
# ============================================================
print("生成图27: F1-FPR散点(含P0)")
points = []
points.append(("C0", c0_metrics.get("f1",0.890), c0_metrics.get("fpr",0.129), C["chronos"], 150))
for k in abl_order:
    m = abl.get(k,{}).get("best_metrics_5",{})
    label = f"消融:{k}"
    points.append((label, m.get("f1",0), m.get("fpr",0), C["moirai"] if k!="full" else C["chronos"], 60))
for name, label in [("freeze_c0","freeze"),("random_init_c0","random_init"),("freeze_train_c0","freeze_train")]:
    m = p0.get(name,{}).get("best_metrics_5",{})
    points.append((label, m.get("f1",0), m.get("fpr",0), C["p0"], 80))
for name, v in dl_tuned.items():
    m = v.get("best_metrics",{})
    points.append((f"DL:{name}", m.get("f1",0), m.get("fpr",0), C["dl"], 60))
for name, v in trad.items():
    m = v.get("best_metrics",{})
    points.append((f"传统:{name}", m.get("f1",0), m.get("fpr",0), C["trad"], 60))

fig, ax = plt.subplots(figsize=(10, 7))
for name, f1, fpr, color, size in points:
    ax.scatter(fpr, f1, color=color, s=size, edgecolor="black", zorder=5, linewidth=0.8)
    ax.annotate(name, xy=(fpr,f1), xytext=(7,5), textcoords="offset points", fontsize=7)
ax.set_xlabel("误报率(FPR)", fontsize=13)
ax.set_ylabel("F1", fontsize=13)
ax.set_title("F1 vs FPR 全实验散点图（左上=最优, V3修复版）", fontsize=15, pad=12)
ax.set_xlim(-0.02, 0.4); ax.set_ylim(0, 1.0)
save(fig, "fig27_f1_fpr_all_scatter.png")

print(f"\n全部图表已生成: {FIG_DIR}")
