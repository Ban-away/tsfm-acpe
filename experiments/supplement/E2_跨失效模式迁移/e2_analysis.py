# -*- coding: utf-8 -*-
"""E2结果分析：生成9×9迁移矩阵热力图 + 迁移损失分析。
E2完成后运行：python e2_analysis.py
"""
import json, os, glob, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

E2_DIR = "/root/autodl-tmp/logs_results/E2_跨失效模式迁移"
OUT_DIR = E2_DIR
DATASETS = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c"]
SEEDS = [42, 123, 456]


def load_results():
    """加载所有E2结果，构建迁移矩阵。"""
    # matrix[train_ds][test_ds] = list of comp5 values (across seeds)
    matrix = {tr: {te: [] for te in DATASETS} for tr in DATASETS}
    
    for fp in glob.glob(f"{E2_DIR}/e2_*_to_DS02_seed*.json"):
        d = json.load(open(fp))
        tr = d["train_ds"]
        te = d["test_ds"]
        comp5 = d.get("best_composite_5", 0)
        matrix[tr][te].append(comp5)
    
    return matrix


def plot_transfer_matrix(matrix):
    """生成9×9迁移矩阵热力图。"""
    # 计算均值矩阵
    mean_matrix = np.full((9, 9), np.nan)
    for i, tr in enumerate(DATASETS):
        for j, te in enumerate(DATASETS):
            vals = matrix[tr][te]
            if vals:
                mean_matrix[i, j] = np.mean(vals)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 对角线（in-domain）用深色，非对角（cross-domain）用渐变
    mask_diag = np.eye(9, dtype=bool)
    
    im = ax.imshow(mean_matrix, cmap="RdYlGn", aspect="auto", vmin=0.3, vmax=0.9)
    
    # 标注数值
    for i in range(9):
        for j in range(9):
            val = mean_matrix[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.5 else "black"
                weight = "bold" if i == j else "normal"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                       color=color, fontsize=9, fontweight=weight)
    
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.set_xticklabels(DATASETS, fontsize=10)
    ax.set_yticklabels(DATASETS, fontsize=10)
    ax.set_xlabel("Test Dataset", fontsize=12)
    ax.set_ylabel("Train Dataset", fontsize=12)
    ax.set_title("E2: Cross-Failure-Mode Transfer Matrix (Composite5, mean of 3 seeds)", fontsize=13)
    
    plt.colorbar(im, ax=ax, label="Composite Score")
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "e2_transfer_matrix.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved: {fp}")
    
    return mean_matrix


def analyze_transfer_loss(matrix):
    """分析迁移损失。"""
    print("\n=== Transfer Loss Analysis ===")
    print(f"{'Train→Test':<15} {'In-domain':<12} {'Cross-domain':<14} {'Loss':<8}")
    print("-" * 50)
    
    losses = []
    for tr in DATASETS:
        in_domain = matrix[tr].get("DS02", [])  # 只测了DS02作为测试集
        if not in_domain:
            continue
        in_mean = np.mean(in_domain)
        
        # cross-domain: train on tr, test on DS02 (if tr != DS02)
        if tr == "DS02":
            print(f"  {tr}→DS02: {in_mean:.4f} (in-domain)")
        else:
            # 对比DS02的in-domain
            ds02_in = matrix.get("DS02", {}).get("DS02", [])
            if ds02_in:
                loss = np.mean(ds02_in) - in_mean
                losses.append(loss)
                print(f"  {tr}→DS02: {in_mean:.4f} (loss={loss:.4f})")
    
    if losses:
        print(f"\nMean transfer loss: {np.mean(losses):.4f} ± {np.std(losses):.4f}")
        print(f"Best transfer: {DATASETS[np.argmax([np.mean(matrix[tr].get('DS02',[0])) for tr in DATASETS if tr != 'DS02'])]}")
        print(f"Worst transfer: {DATASETS[np.argmin([np.mean(matrix[tr].get('DS02',[0])) for tr in DATASETS if tr != 'DS02'])]}")


def main():
    matrix = load_results()
    total = sum(len(matrix[tr][te]) for tr in DATASETS for te in DATASETS)
    print(f"Loaded {total} E2 results")
    
    if total == 0:
        print("No E2 results found. Run E2 experiments first.")
        return
    
    # 统计
    for tr in DATASETS:
        vals = matrix[tr].get("DS02", [])
        if vals:
            print(f"  {tr}→DS02: {len(vals)} seeds, comp5={np.mean(vals):.4f}±{np.std(vals):.4f}")
    
    # 热力图
    mean_matrix = plot_transfer_matrix(matrix)
    
    # 迁移损失分析
    analyze_transfer_loss(matrix)
    
    # 保存汇总
    summary = {}
    for tr in DATASETS:
        for te in DATASETS:
            vals = matrix[tr][te]
            if vals:
                summary[f"{tr}_to_{te}"] = {
                    "n_seeds": len(vals),
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals)), 4),
                }
    
    out_fp = os.path.join(OUT_DIR, "e2_transfer_summary.json")
    with open(out_fp, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved: {out_fp}")


if __name__ == "__main__":
    main()
