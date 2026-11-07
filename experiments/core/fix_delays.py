# -*- coding: utf-8 -*-
"""修复检测延迟：行号→飞行周期转换 + 统计显著性检验。

修复1: 检测延迟从行号转换为飞行周期（cyc）
修复2: A组3种子 vs 基线的配对统计（逐机组胜出次数 + 简单t检验）
"""
import numpy as np, json, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
RESULTS_DIR = "/root/autodl-tmp/code/runs/full_validation"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

W = 90; STRIDE = 60
TEST_UNITS = [11, 14, 15, 20]

print("=== 修复1: 检测延迟行号→周期 ===")

# 加载检测结果
with open(os.path.join(RESULTS_DIR, "K_detection_delay.json")) as f:
    delay_data = json.load(f)

per_unit = delay_data["results"]["per_unit"]
fixed_delays = {}

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    cyc = ud["cyc"]  # 每行的飞行周期
    first_row = ud["first_row"]
    
    r = per_unit[str(u)]
    t_s_row = r["t_s_cycle"]  # 实际是行号（全局）
    alarm_row = r["delays"]["P99"]["alarm_cycle"]  # 也是行号
    
    # 转换为局部行号（机组内）
    t_s_local = t_s_row - first_row
    alarm_local = alarm_row - first_row if alarm_row > 0 else -1
    
    # 转换为飞行周期
    if alarm_local >= 0 and alarm_local < len(cyc):
        alarm_cyc = int(cyc[alarm_local])
    else:
        alarm_cyc = -1
    
    if t_s_local >= 0 and t_s_local < len(cyc):
        t_s_cyc = int(cyc[t_s_local])
    else:
        t_s_cyc = -1
    
    delay_cyc = alarm_cyc - t_s_cyc if alarm_cyc > 0 and t_s_cyc > 0 else None
    
    fixed_delays[u] = {
        "t_s_cycle": t_s_cyc,
        "alarm_cycle": alarm_cyc,
        "delay_cycles": delay_cyc,
        "early_warning": delay_cyc < 0 if delay_cyc is not None else False,
        "lead_cycles": int(-delay_cyc) if delay_cyc and delay_cyc < 0 else 0,
        "total_cycles": int(cyc.max()),
    }
    
    status = f"提前{fixed_delays[u]['lead_cycles']}周期" if delay_cyc and delay_cyc < 0 else \
             f"延迟{delay_cyc}周期" if delay_cyc else "未告警"
    print(f"  u{u}: t_s={t_s_cyc}周期, 告警={alarm_cyc}周期, {status}, 总周期={cyc.max()}")

# 保存修复后的检测延迟
delay_data["results"]["per_unit_fixed"] = {str(k): v for k, v in fixed_delays.items()}
delay_data["results"]["note"] = "per_unit 使用行号（错误），per_unit_fixed 使用飞行周期（正确）"
with open(os.path.join(RESULTS_DIR, "K_detection_delay.json"), "w") as f:
    json.dump(delay_data, f, indent=2, default=str)
print("  已保存修复版")

print("\n=== 修复2: 统计显著性检验 ===")

# 加载 A 组 3 种子结果
a_seeds = {}
for s in [42, 123, 2024]:
    with open(os.path.join(RESULTS_DIR, f"A_final_s{s}.json")) as f:
        a_seeds[s] = json.load(f)["results"]["per_unit"]

# 加载基线
baselines = {}
for name in ["G_cnn_ae", "H_itrans_vae", "J_itrans_vae_film", "I_chronos_deterministic"]:
    fpath = os.path.join(RESULTS_DIR, f"{name}.json")
    if os.path.exists(fpath):
        with open(fpath) as f:
            baselines[name] = json.load(f)["results"]["per_unit"]

# 逐机组配对比较（A组均值 vs 基线）
print(f"\n{'机组':<6} {'A组late_max':<14} {'基线':<20} {'A胜':<6}")
print("-" * 50)

for u in TEST_UNITS:
    a_vals = [a_seeds[s][str(u)]["late_max"] for s in a_seeds]
    a_mean = np.mean(a_vals)
    a_std = np.std(a_vals)
    
    row = f"  u{u:<4} {a_mean:.4f}±{a_std:.4f}  "
    
    for bname, bdata in baselines.items():
        b_val = bdata[str(u)]["late_max"]
        win = "✅" if a_mean > b_val else "❌"
        row += f"{bname[:12]}={b_val:.4f} {win}  "
    
    print(row)

# A 组 mean±std 汇总
print(f"\nA组 late_max mean±std (3种子):")
for u in TEST_UNITS:
    vals = [a_seeds[s][str(u)]["late_max"] for s in a_seeds]
    print(f"  u{u}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

# A 组总体
all_a_late = []
for s in a_seeds:
    vals = [a_seeds[s][str(u)]["late_max"] for u in TEST_UNITS]
    all_a_late.append(np.mean(vals))
print(f"\n  总体: {np.mean(all_a_late):.4f} ± {np.std(all_a_late):.4f}")

# 简单配对t检验（A组 vs 每个基线，逐机组配对）
from scipy import stats as scipy_stats

print(f"\n配对t检验 (A组均值 vs 基线, n=4机组):")
for bname, bdata in baselines.items():
    a_vals = [np.mean([a_seeds[s][str(u)]["late_max"] for s in a_seeds]) for u in TEST_UNITS]
    b_vals = [bdata[str(u)]["late_max"] for u in TEST_UNITS]
    t_stat, p_val = scipy_stats.ttest_rel(a_vals, b_vals)
    sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else "ns"
    print(f"  vs {bname:25s}: t={t_stat:.3f}, p={p_val:.4f} {sig}")

print("\nDONE")
