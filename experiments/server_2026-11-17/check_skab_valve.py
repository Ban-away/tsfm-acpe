# -*- coding: utf-8 -*-
"""检查SKAB valve目录的标签格式。"""
import pandas as pd, os, sys, io, glob
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

print("=== SKAB valve1 ===")
csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
print(f"valve1文件数: {len(csvs)}")
if csvs:
    df = pd.read_csv(csvs[0], index_col=0)
    print(f"  {os.path.basename(csvs[0])}: {df.shape}")
    print(f"  列: {list(df.columns)}")
    last_col = df.columns[-1]
    print(f"  最后一列 {last_col}: dtype={df[last_col].dtype}")
    if df[last_col].dtype in ["int64", "bool", "float64"]:
        p = df[last_col].sum() / len(df)
        print(f"  异常率: {p:.2%}")
    # 汇总所有valve1文件
    all_p = []
    for f in csvs:
        d = pd.read_csv(f, index_col=0)
        lc = d.columns[-1]
        if d[lc].dtype in ["int64", "bool", "float64"]:
            all_p.append(d[lc].sum() / len(d))
    if all_p:
        import numpy as np
        print(f"  valve1平均异常率: {np.mean(all_p):.2%} (范围{min(all_p):.2%}~{max(all_p):.2%})")

print("\n=== SKAB valve2 ===")
csvs2 = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve2/*.csv"))
print(f"valve2文件数: {len(csvs2)}")
if csvs2:
    df = pd.read_csv(csvs2[0], index_col=0)
    print(f"  {os.path.basename(csvs2[0])}: {df.shape}")
    print(f"  列: {list(df.columns)}")
