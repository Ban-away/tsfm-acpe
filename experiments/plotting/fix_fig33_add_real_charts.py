# -*- coding: utf-8 -*-
"""
修复fig33(真实ROC替代伪造曲线) + 新增fig51(分数分布) + fig52(真实PR曲线)
全部基于sq_analysis_data.npz / attn_eval_data.npz的真实per-window分数
"""
import numpy as np, os, sys, io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150; plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.facecolor"] = "white"; plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.grid"] = True; plt.rcParams["grid.alpha"] = 0.3; plt.rcParams["grid.linestyle"] = "--"

C = {"chronos":"#1565C0","highlight":"#AD1457","cross":"#00838F","moirai":"#EF6C00"}
DATA = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\实验数据"
FIG = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\图表"
V5 = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\1-中期考核\方案设计\V5\图表"

# 加载真实数据
c0 = np.load(os.path.join(DATA, "sq_analysis_data.npz"), allow_pickle=True)
attn = np.load(os.path.join(DATA, "attn_eval_data.npz"), allow_pickle=True)

c0_scores = c0['test_scores_max']; c0_y = c0['test_y']; c0_yl = c0['test_yl']
at_scores = attn['test_scores_max']; at_y = attn['test_y']; at_yl = attn['test_yl']

def save(fig, cat, name):
    for d in [os.path.join(FIG, cat), os.path.join(V5, cat)]:
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name))
    plt.close(fig)
    print(f"  [OK] {cat}/{name}")

# ============================================================
# fig33 修复: 真实ROC曲线 (C0 + attention + random)
# ============================================================
print("重绘fig33: 真实ROC")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, y, yl_label, title in [(axes[0], c0_y, "full", "ROC (full退化段)"), (axes[1], c0_yl, "late", "ROC (late退化后半段)")]:
    fpr_c0, tpr_c0, _ = roc_curve(y, c0_scores)
    roc_c0 = auc(fpr_c0, tpr_c0)
    fpr_at, tpr_at, _ = roc_curve(y, at_scores)
    roc_at = auc(fpr_at, tpr_at)
    ax.plot(fpr_c0, tpr_c0, color=C["chronos"], lw=2.5, label=f"Chronos-FRD (AUC={roc_c0:.4f})")
    ax.plot(fpr_at, tpr_at, color=C["highlight"], lw=2, label=f"时序注意力 (AUC={roc_at:.4f})")
    ax.plot([0,1],[0,1],"--",color="gray",lw=1.5,label="随机 (AUC=0.5)")
    ax.fill_between(fpr_c0, tpr_c0, alpha=0.1, color=C["chronos"])
    ax.set_xlabel("误报率 FPR", fontsize=12); ax.set_ylabel("召回率 TPR", fontsize=12)
    ax.set_title(title, fontsize=13); ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim(-0.02,1.02); ax.set_ylim(-0.02,1.05)
plt.suptitle("真实ROC曲线（基于per-window异常分数计算，非示意）", fontsize=15, y=1.02)
save(fig, "13_混淆矩阵与ROC", "fig33_roc_curves.png")

# ============================================================
# fig51 新增: 异常分数分布 (健康vs异常) — 展示可分性
# ============================================================
print("新增fig51: 分数分布")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
healthy = c0_scores[~c0_y]; anomaly = c0_scores[c0_y]
# 左: 直方图(log尺度)
ax = axes[0]
bins = np.logspace(np.log10(max(healthy.min(),1e-6)), np.log10(anomaly.max()), 60)
ax.hist(healthy, bins=bins, alpha=0.6, color=C["cross"], label=f"健康(n={len(healthy)})", density=True)
ax.hist(anomaly, bins=bins, alpha=0.6, color=C["highlight"], label=f"异常(n={len(anomaly)})", density=True)
ax.set_xscale("log"); ax.set_xlabel("异常分数(log)", fontsize=12); ax.set_ylabel("密度", fontsize=12)
ax.set_title("健康vs异常分数分布(重叠区=误报/漏报来源)", fontsize=12); ax.legend(fontsize=10)
# 右: 箱线图+分位数
ax = axes[1]
bp = ax.boxplot([healthy, anomaly], tick_labels=["健康","异常"], patch_artist=True, widths=0.5,
                boxprops=dict(facecolor=C["chronos"], alpha=0.4), showfliers=False)
bp["boxes"][0].set_facecolor(C["cross"]); bp["boxes"][0].set_alpha(0.5)
bp["boxes"][1].set_facecolor(C["highlight"]); bp["boxes"][1].set_alpha(0.5)
# 标注P99阈值
thr = np.percentile(c0['val_scores_max'], 99)
ax.axhline(y=thr, color="red", linestyle="--", lw=2, label=f"验证集P99阈值={thr:.4f}")
ax.set_yscale("log"); ax.set_ylabel("异常分数(log)", fontsize=12)
ax.set_title("分数箱线图+P99阈值位置", fontsize=12); ax.legend(fontsize=10)
plt.suptitle("异常分数可分性分析（真实数据）", fontsize=15, y=1.02)
save(fig, "13_混淆矩阵与ROC", "fig51_score_distribution.png")

# ============================================================
# fig52 新增: 真实PR曲线
# ============================================================
print("新增fig52: 真实PR曲线")
fig, ax = plt.subplots(figsize=(8, 6))
prec_c0, rec_c0, _ = precision_recall_curve(c0_y, c0_scores)
ap_c0 = average_precision_score(c0_y, c0_scores)
prec_at, rec_at, _ = precision_recall_curve(at_y, at_scores)
ap_at = average_precision_score(at_y, at_scores)
ax.plot(rec_c0, prec_c0, color=C["chronos"], lw=2.5, label=f"Chronos-FRD (AP={ap_c0:.4f})")
ax.plot(rec_at, prec_at, color=C["highlight"], lw=2, label=f"时序注意力 (AP={ap_at:.4f})")
base = c0_y.mean()
ax.axhline(y=base, color="gray", linestyle="--", lw=1.5, label=f"随机基线 (AP={base:.3f})")
ax.fill_between(rec_c0, prec_c0, alpha=0.1, color=C["chronos"])
ax.set_xlabel("召回率 Recall", fontsize=12); ax.set_ylabel("精确率 Precision", fontsize=12)
ax.set_title("真实PR曲线（不平衡数据下比ROC更敏感）", fontsize=14, pad=12)
ax.legend(fontsize=10, loc="lower left"); ax.set_xlim(-0.02,1.02); ax.set_ylim(-0.02,1.05)
save(fig, "13_混淆矩阵与ROC", "fig52_pr_curves.png")

print("\nfig33修复+fig51/52新增完成（全部真实数据）")
