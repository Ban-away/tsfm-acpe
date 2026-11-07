# -*- coding: utf-8 -*-
"""E3 四臂对比结果绘图脚本。
从 logs_results/E3_工况处理四臂/ 读取各臂JSON结果，生成对比图表。
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "/root/autodl-tmp/logs_results/E3_工况处理四臂"
SEEDS = [42, 123, 456]
ARMS = ["A_none", "B_corrected", "C_binmean", "D_film"]
ARM_LABELS = ["A: None\n(noFiLM)", "B: ISO Corrected\n(noFiLM)", "C: Bin-Mean\n(noFiLM)", "D: FiLM\n(full C0)"]
ARM_COLORS = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]


def load_results():
    """加载所有臂所有种子的结果。"""
    results = {}
    for arm in ARMS:
        results[arm] = []
        for seed in SEEDS:
            fp = os.path.join(OUT_DIR, f"e3_{arm}_seed{seed}.json")
            if os.path.exists(fp):
                with open(fp) as f:
                    d = json.load(f)
                results[arm].append(d)
    return results


def plot_composite_comparison(results):
    """图1: 四臂综合得分对比（柱状图 + 误差棒）。"""
    fig, ax = plt.subplots(figsize=(10, 6))
    composites_5 = []; composites_8 = []
    for arm in ARMS:
        data = results.get(arm, [])
        c5 = [d["best_composite_5"] for d in data if "best_composite_5" in d]
        c8 = [d["best_composite"] for d in data if "best_composite" in d]
        composites_5.append(c5)
        composites_8.append(c8)

    x = np.arange(len(ARMS))
    width = 0.35

    means_5 = [np.mean(c) if c else 0 for c in composites_5]
    stds_5 = [np.std(c) if c else 0 for c in composites_5]
    means_8 = [np.mean(c) if c else 0 for c in composites_8]
    stds_8 = [np.std(c) if c else 0 for c in composites_8]

    bars1 = ax.bar(x - width/2, means_5, width, yerr=stds_5, label="5-metric composite",
                   color=[c + "aa" for c in ARM_COLORS], capsize=5, edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width/2, means_8, width, yerr=stds_8, label="8-metric composite",
                   color=ARM_COLORS, capsize=5, edgecolor="black", linewidth=0.5)

    # 标注数值
    for bar, m, s in zip(bars1, means_5, stds_5):
        if m > 0:
            ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.005,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=9)
    for bar, m, s in zip(bars2, means_8, stds_8):
        if m > 0:
            ax.text(bar.get_x() + bar.get_width()/2, m + s + 0.005,
                    f"{m:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Composite Score", fontsize=12)
    ax.set_title("E3: Working Condition Processing — Four-Arm Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(ARM_LABELS, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "e3_four_arm_comparison.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved: {fp}")


def plot_multi_metric(results):
    """图2: 四臂多指标对比（分组柱状图）。"""
    metrics = ["f1", "auc_late", "auc_full", "acc"]
    metric_labels = ["F1", "AUC(late)", "AUC(full)", "Accuracy"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5), sharey=False)
    for ax, metric, mlabel in zip(axes, metrics, metric_labels):
        vals = []; errs = []
        for arm in ARMS:
            data = results.get(arm, [])
            v = [d["best_metrics_5"].get(metric, 0) for d in data if "best_metrics_5" in d]
            vals.append(np.mean(v) if v else 0)
            errs.append(np.std(v) if v else 0)
        bars = ax.bar(range(len(ARMS)), vals, yerr=errs, color=ARM_COLORS,
                      capsize=4, edgecolor="black", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(mlabel, fontsize=12)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels(["A", "B", "C", "D"], fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("E3: Four-Arm Multi-Metric Comparison (C0 Protocol)", fontsize=14, y=1.02)
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "e3_multi_metric.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved: {fp}")


def plot_f1_fpr_tradeoff(results):
    """图3: F1-FPR Pareto散点图。"""
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, arm in enumerate(ARMS):
        data = results.get(arm, [])
        for d in data:
            m = d.get("best_metrics_5", {})
            f1 = m.get("f1", 0)
            fpr = m.get("fpr", 0)
            ax.scatter(fpr, f1, color=ARM_COLORS[i], s=100, alpha=0.7,
                       edgecolor="black", linewidth=0.5, zorder=3)
        # 均值标注
        if data:
            f1s = [d["best_metrics_5"]["f1"] for d in data]
            fprs = [d["best_metrics_5"]["fpr"] for d in data]
            ax.scatter(np.mean(fprs), np.mean(f1s), color=ARM_COLORS[i], s=200,
                       marker="*", edgecolor="black", linewidth=1, zorder=4)
            ax.annotate(ARM_LABELS[i].split("\n")[0], (np.mean(fprs), np.mean(f1s)),
                        textcoords="offset points", xytext=(10, 5), fontsize=10)

    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("E3: F1 vs FPR Trade-off (Four Arms)", fontsize=14)
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 0.35)
    ax.set_ylim(0.5, 1.0)
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "e3_f1_fpr_pareto.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved: {fp}")


def main():
    results = load_results()
    total = sum(len(v) for v in results.values())
    if total == 0:
        print("No results found. Run E3 experiments first.")
        return

    print(f"Loaded {total} results across {sum(1 for v in results.values() if v)} arms")
    for arm in ARMS:
        data = results.get(arm, [])
        if data:
            print(f"  {arm}: {len(data)} seeds")
            for d in data:
                m = d.get("best_metrics_5", {})
                print(f"    seed={d['seed']}: composite_5={d.get('best_composite_5','?'):.4f} "
                      f"F1={m.get('f1','?'):.4f} AUC_l={m.get('auc_late','?'):.4f} "
                      f"FPR={m.get('fpr','?'):.4f} VUS-PR={d.get('vus_pr','?')}")

    plot_composite_comparison(results)
    plot_multi_metric(results)
    plot_f1_fpr_tradeoff(results)
    print("\nAll plots generated.")


if __name__ == "__main__":
    main()
