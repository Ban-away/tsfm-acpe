# -*- coding: utf-8 -*-
"""诊断PHM2025：传感器与退化标签的相关性 + 训练/测试分割检查。"""
import pandas as pd, numpy as np, sys, io, json, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
exclude = ["ESN", "Cycles_Since_New", "Snapshot", "Cycles_to_WW", "Cycles_to_HPC_SV", "Cycles_to_HPT_SV",
           "Cumulative_WWs", "Cumulative_HPC_SVs", "Cumulative_HPT_SVs"]
sensor_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64", "float32"]]

print("=== PHM2025 传感器列 ===")
print(f"传感器({len(sensor_cols)}): {sensor_cols}")

# 1. 传感器与Cycles_to_WW的相关性
print("\n=== 传感器与Cycles_to_WW相关性 ===")
rul = df["Cycles_to_WW"].values.astype(float)
rul = np.nan_to_num(rul, nan=np.nanmax(rul))
correlations = {}
for col in sensor_cols:
    vals = df[col].values.astype(float)
    vals = np.nan_to_num(vals, nan=0)
    if np.std(vals) > 0:
        corr = np.corrcoef(vals, rul)[0, 1]
        correlations[col] = corr
        print(f"  {col}: r={corr:.3f}")

# 2. 检查每台发动机的传感器变化趋势
print("\n=== 各发动机传感器趋势（首尾对比） ===")
for esn in sorted(df.ESN.unique()):
    r = df[df.ESN == esn].sort_values("Cycles_Since_New")
    rul_vals = r["Cycles_to_WW"].values
    print(f"\n  ESN {esn}: {len(r)} cycles, RUL {rul_vals.min():.0f}→{rul_vals.max():.0f}")
    # 首尾10%的传感器均值对比
    n10 = max(5, len(r) // 10)
    early = r.head(n10)
    late = r.tail(n10)
    for col in sensor_cols[:6]:
        e_mean = early[col].mean()
        l_mean = late[col].mean()
        if not np.isnan(e_mean) and not np.isnan(l_mean) and abs(e_mean) > 0:
            change = (l_mean - e_mean) / abs(e_mean) * 100
            print(f"    {col}: 早={e_mean:.2f} → 晚={l_mean:.2f} ({change:+.1f}%)")

# 3. 检查窗口化时的训练/验证分割
print("\n=== 训练/验证分割检查 ===")
# 当前分割：正常段50/50分train/val
# 问题：4台发动机的正常段可能太短
rul_threshold = 200  # abs200标签
labels = (rul < rul_threshold).astype(int)
normal_mask = labels == 0
print(f"正常段总行数: {normal_mask.sum()}")
print(f"异常段总行数: {int((labels==1).sum())}")

# 按发动机看正常段
for esn in sorted(df.ESN.unique()):
    mask = (df.ESN.values == esn) & normal_mask
    n_normal = mask.sum()
    print(f"  ESN {esn}: 正常段={n_normal}行, 窗口数(W=60)={n_normal//60}")

# 4. Cumulative_WWs（累计磨损）与传感器相关性
print("\n=== 累计磨损(Cumulative_WWs)与传感器相关性 ===")
ww = df["Cumulative_WWs"].values.astype(float)
ww = np.nan_to_num(ww, nan=0)
for col in sensor_cols:
    vals = df[col].values.astype(float)
    vals = np.nan_to_num(vals, nan=0)
    if np.std(vals) > 0 and np.std(ww) > 0:
        corr = np.corrcoef(vals, ww)[0, 1]
        if abs(corr) > 0.3:
            print(f"  {col}: r={corr:.3f} {'← 有相关性' if abs(corr)>0.5 else ''}")
