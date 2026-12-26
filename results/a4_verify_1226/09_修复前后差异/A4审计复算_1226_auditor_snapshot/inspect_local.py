# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np, pandas as pd
from pathlib import Path
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 60)
B = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订")
G = B / "Gemini方案改造_20261225" / "results"
R1 = B / "燃机退化研究路线论证_20261223" / "公开数据与模型设计"
def hdr(p, n=3):
    p = Path(p)
    if not p.exists(): print("MISSING", p); return None
    df = pd.read_csv(p, nrows=n)
    print(f"\n### {p.relative_to(B)}  cols={list(df.columns)}")
    return df
def cols(p):
    p=Path(p)
    if not p.exists(): print("MISSING",p); return
    df=pd.read_csv(p,nrows=5)
    print(f"{p.name}: {list(df.columns)}")

print("=== E1 files ==="); print(sorted(x.name for x in (G/'E1_attention_physics').iterdir()))
print("=== E2 files ==="); print(sorted(x.name for x in (G/'E2_slow_fast').iterdir()))
print("=== E0 c2_masked ==="); print(sorted(x.name for x in (G/'E0_baselines'/'c2_masked').iterdir()) if (G/'E0_baselines'/'c2_masked').exists() else "none")

for p in [G/'final_summary/all_units_merged.csv', G/'E8_final/e8_champions/e8_champions_units.csv',
          G/'E8_final/e8_orig_eval/e8_orig_units.csv', G/'E4_hetero_trend/e4_trend_units.csv',
          G/'E0_baselines/e0_units.csv', G/'E6_icl_transfer/e6_units.csv', G/'E7_distillation/metrics.csv',
          G/'E1_attention_physics/unit_metrics.csv', G/'E2_slow_fast/unit_metrics.csv',
          G/'final_summary/age_negative_controls.csv', G/'final_summary/stats_paired_holm.csv']:
    cols(p)

# stage structure of merged
m = pd.read_csv(G/'final_summary/all_units_merged.csv')
print("\n=== merged shape ===", m.shape)
print("columns:", list(m.columns))
for c in ['stage','family','method','seed']:
    if c in m.columns:
        print(c, "nunique", m[c].nunique(), "vals", sorted(m[c].unique())[:30])
# duplicate keys
key=['family','method','seed','unit']
if all(k in m.columns for k in key):
    print("dup keys:", int(m.duplicated(key).sum()))
    print(m.groupby('family').size())
