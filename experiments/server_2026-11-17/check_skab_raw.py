# -*- coding: utf-8 -*-
"""检查SKAB文件原始格式。"""
import pandas as pd, sys, io, glob, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
print(f"valve1文件: {len(csvs)}")
# 看第一个文件的原始前3行
with open(csvs[0], "r") as f:
    for i, line in enumerate(f):
        if i < 3:
            print(f"  行{i}: {line[:200]}")
        else:
            break

# 尝试不同分隔符
for sep in [",", ";", "\t"]:
    df = pd.read_csv(csvs[0], sep=sep)
    print(f"\n  sep='{sep}': shape={df.shape}, 列数={len(df.columns)}")
    if len(df.columns) > 1:
        print(f"  列: {list(df.columns)}")
        last = df.columns[-1]
        if df[last].dtype in ["int64", "bool", "float64"]:
            p = df[last].sum() / len(df)
            print(f"  {last}: 异常率={p:.2%}")
        break

# 汇总valve1所有文件
print("\n--- valve1汇总 ---")
all_data = []
for f in csvs:
    for sep in [",", ";"]:
        df = pd.read_csv(f, sep=sep)
        if len(df.columns) > 1:
            all_data.append(df)
            break
if all_data:
    df_all = pd.concat(all_data, ignore_index=True)
    last = df_all.columns[-1]
    print(f"  合并: {df_all.shape}")
    if df[last].dtype in ["int64", "bool", "float64"]:
        p = df_all[last].sum() / len(df_all)
        trivial = 2*p/(1+p)
        print(f"  {last}: 异常率={p:.2%}, 全正F1={trivial:.3f}")
