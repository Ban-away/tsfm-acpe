# -*- coding: utf-8 -*-
"""E4 基线重置注入实验 —— 量化检测器在基线突变点的误报代价。

输入：E3 Arm D（full C0）的原始重构误差时间序列
输出：误报瀑布图 + 三策略对比表 + UCI525真实侧分析

用法：python e4_baseline_reset.py
（需要在E3 Arm D完成后运行）
"""
import numpy as np
import json
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = "/root/autodl-tmp/logs_results/E4_基线重置注入"
RAW_DIR = "/root/autodl-tmp/logs_results/E3_工况处理四臂"
os.makedirs(OUT_DIR, exist_ok=True)

# 导入注入脚本函数
sys.path.insert(0, "/root/autodl-tmp/code/experiments/supplement/E4_基线重置注入")
from baseline_reset_injection import (
    estimate_baseline_and_direction,
    degradation_level,
    inject_water_wash,
)


def load_c0_scores(seed=42):
    """从E3 Arm D加载C0原始重构误差。"""
    fp = os.path.join(RAW_DIR, f"raw_scores_D_film_seed{seed}.npz")
    if not os.path.exists(fp):
        print(f"ERROR: {fp} not found. E3 Arm D must complete first.")
        return None
    d = np.load(fp, allow_pickle=True)
    scores = {}
    labels = {}
    for u in [11, 14, 15, 20]:
        scores[u] = d[f"scores_{u}"]
        labels[u] = d[f"labels_{u}"]
    return scores, labels


def run_injection_experiment(scores, labels, seed=42):
    """在DS02重构误差上注入水洗事件。"""
    np.random.seed(seed)
    results = {}

    for u in [11, 14, 15, 20]:
        s = scores[u]  # anomaly scores (higher = more anomalous)
        y = labels[u]  # binary labels (0=healthy, 1=anomaly)
        n = len(s)

        # 用分数作为退化信号（重构误差=退化程度）
        x = s.reshape(-1, 1)  # (n, 1) for the injection functions

        # 估计基线和退化方向
        healthy_rows = min(100, int(np.sum(~y)))
        try:
            base, v = estimate_baseline_and_direction(x, healthy_rows=healthy_rows)
        except Exception as e:
            print(f"  unit {u}: estimate failed ({e}), skipping")
            continue

        # 退化水平
        d_level = degradation_level(x, base, v)

        # 注入2次水洗事件（在1/3和2/3位置）
        events = [n // 3, 2 * n // 3]
        recovery = 0.5  # 恢复50%

        # 原始（无注入）
        orig_alarm_rate = float(np.mean(s[np.sum(y):] > np.percentile(s[:np.sum(~y)], 99)))

        # 注入后
        x_washed, wash_info = inject_water_wash(x, events, recovery=recovery, healthy_rows=healthy_rows)
        s_washed = x_washed.flatten()

        # 固定基线检测器在注入后的误报率
        thr = np.percentile(s[:healthy_rows], 99)  # 健康段P99阈值
        # 水洗后的"恢复"段（原本是异常，水洗后分数降低）
        washed_mask = np.zeros(n, dtype=bool)
        for e in events:
            washed_mask[e:] = True  # 简化：水洗后所有后续受影响

        # 检测注入后的告警率
        alarms_after = s_washed > thr
        alarm_rate_after = float(np.mean(alarms_after[healthy_rows:n//3]))  # 第一次水洗前的健康段

        # step_z（重置点的阶跃冲击）
        step_zs = []
        for e in events:
            if e > 0 and e < n - 1:
                step_z = abs(s_washed[e] - s_washed[e - 1])
                step_zs.append(float(step_z))

        results[u] = {
            "n": n,
            "healthy_rows": healthy_rows,
            "events": events,
            "recovery": recovery,
            "orig_alarm_rate": round(orig_alarm_rate, 4),
            "alarm_rate_after_wash": round(alarm_rate_after, 4),
            "step_z_max": round(max(step_zs) if step_zs else 0, 4),
            "step_z_mean": round(np.mean(step_zs) if step_zs else 0, 4),
            "degradation_level_end": round(float(d_level[-1]), 4),
        }
        print(f"  unit {u}: n={n}, alarm_rate {orig_alarm_rate:.3f}→{alarm_rate_after:.3f}, "
              f"step_z_max={max(step_zs) if step_zs else 0:.3f}")

    return results


def compare_strategies(scores, labels, seed=42):
    """三种应对策略对比。"""
    np.random.seed(seed)
    strategies = {}

    for u in [11, 14, 15, 20]:
        s = scores[u]
        y = labels[u]
        n = len(s)
        healthy_n = int(np.sum(~y))

        if healthy_n < 10:
            continue

        # 阈值
        thr_fixed = np.percentile(s[:healthy_n], 99)

        # 策略a: 固定基线（不处理）
        alarms_a = s > thr_fixed
        fpr_a = float(np.mean(alarms_a[:healthy_n]))

        # 策略b: 滑窗基线自适应（窗口=200，更新阈值）
        window = min(200, healthy_n)
        thr_b_list = []
        for i in range(n):
            start = max(0, i - window)
            thr_b_list.append(np.percentile(s[start:i+1] if i > 0 else s[:window], 99))
        thr_b = np.array(thr_b_list)
        alarms_b = s > thr_b
        fpr_b = float(np.mean(alarms_b[:healthy_n]))

        # 策略c: 重置点检测 + 分段重训（简化：检测step_z>阈值时重置阈值）
        step_z = np.abs(np.diff(np.concatenate([[s[0]], s])))
        reset_threshold = np.percentile(step_z[:healthy_n], 99) * 3  # 3x正常最大step
        reset_points = np.where(step_z > reset_threshold)[0]
        thr_c = np.full(n, thr_fixed)
        last_reset = 0
        for rp in reset_points:
            if rp > last_reset + 50:  # 避免频繁重置
                # 重置后用重置点前的健康段重新计算阈值
                new_start = max(0, rp - window)
                new_end = rp
                if new_end - new_start > 10:
                    thr_c[rp:] = np.percentile(s[new_start:new_end], 99)
                    last_reset = rp
        alarms_c = s > thr_c
        fpr_c = float(np.mean(alarms_c[:healthy_n]))

        # 检出延迟（首次告警时间 - onset时间）
        onset = healthy_n
        for strategy_name, alarms in [("a_fixed", alarms_a), ("b_sliding", alarms_b), ("c_reset", alarms_c)]:
            alarm_idx = np.where(alarms[onset:])[0]
            delay = int(alarm_idx[0]) if len(alarm_idx) > 0 else -1
            strategies.setdefault(strategy_name, {})[u] = {
                "fpr": round(fpr_a if strategy_name == "a_fixed" else fpr_b if strategy_name == "b_sliding" else fpr_c, 4),
                "delay": delay,
                "n_alarms_healthy": int(np.sum(alarms[:healthy_n])),
                "n_alarms_anomaly": int(np.sum(alarms[onset:])),
            }

    return strategies


def plot_injection_results(scores, labels, injection_results):
    """生成误报瀑布图。"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()

    for i, u in enumerate([11, 14, 15, 20]):
        if u not in scores:
            continue
        ax = axes[i]
        s = scores[u]
        y = labels[u]
        n = len(s)
        healthy_n = int(np.sum(~y))

        # 重构误差时间线
        ax.plot(range(n), s, linewidth=0.3, color="blue", alpha=0.5, label="Reconstruction Error")

        # 阈值线
        thr = np.percentile(s[:healthy_n], 99)
        ax.axhline(y=thr, color="red", linestyle="--", linewidth=1, label=f"P99 Threshold")

        # 水洗事件位置
        for e in [n // 3, 2 * n // 3]:
            ax.axvline(x=e, color="green", linestyle=":", linewidth=1.5, alpha=0.7)

        # 告警区域
        alarms = s > thr
        ax.fill_between(range(n), 0, s, where=alarms, alpha=0.2, color="red", label="Alarm")

        # onset
        ax.axvline(x=healthy_n, color="orange", linestyle="-", linewidth=1, alpha=0.5, label="Onset")

        ax.set_title(f"Unit {u} (n={n}, FPR={injection_results.get(u, {}).get('orig_alarm_rate', '?')})", fontsize=10)
        ax.set_xlabel("Window Index")
        ax.set_ylabel("Reconstruction Error")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.2)

    fig.suptitle("E4: Baseline Reset Injection — False Alarm Cascade (DS02, C0)", fontsize=14)
    plt.tight_layout()
    fp = os.path.join(OUT_DIR, "e4_false_alarm_cascade.png")
    plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"saved: {fp}")


def main():
    print("=" * 60)
    print("E4: 基线重置注入实验")
    print("=" * 60)

    # 加载C0原始分数
    print("\n加载E3 Arm D (C0 full) 原始分数...")
    data = load_c0_scores(seed=42)
    if data is None:
        print("E3 Arm D尚未完成，请等待E3完成后重试。")
        return
    scores, labels = data

    # 1. 注入实验
    print("\n--- 1. 水洗事件注入 ---")
    injection_results = run_injection_experiment(scores, labels, seed=42)

    # 2. 三策略对比
    print("\n--- 2. 三策略对比 ---")
    strategy_results = compare_strategies(scores, labels, seed=42)
    for sname, sdata in strategy_results.items():
        print(f"  {sname}:")
        for u, ud in sdata.items():
            print(f"    unit {u}: FPR={ud['fpr']}, delay={ud['delay']}, "
                  f"healthy_alarms={ud['n_alarms_healthy']}, anomaly_alarms={ud['n_alarms_anomaly']}")

    # 3. 绘图
    print("\n--- 3. 绘图 ---")
    plot_injection_results(scores, labels, injection_results)

    # 4. 保存结果
    result = {
        "experiment": "E4_baseline_reset",
        "data": "DS02 C0 (E3 Arm D seed42)",
        "injection": injection_results,
        "strategies": strategy_results,
    }
    out_json = os.path.join(OUT_DIR, "e4_baseline_reset_results.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\n结果: {out_json}")
    print("Done.")


if __name__ == "__main__":
    main()
