# -*- coding: utf-8 -*-
"""分析各数据集标签分布——上传到服务器执行。"""
import pandas as pd, numpy as np, glob, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

print("=" * 60)
print("PHM2025 Cycles_to_WW 分布分析")
print("=" * 60)
df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
rul = df["Cycles_to_WW"].dropna()
print(f"总行数: {len(df)}, 发动机数: {df.ESN.nunique()}")
print(f"Cycles_to_WW: min={rul.min():.0f} max={rul.max():.0f} mean={rul.mean():.0f} median={rul.median():.0f}")
print(f"\n各发动机:")
for esn in sorted(df.ESN.unique()):
    r = df[df.ESN == esn]
    print(f"  ESN {esn}: {len(r)} cycles, WW范围[{r.Cycles_to_WW.min():.0f}, {r.Cycles_to_WW.max():.0f}]")

print(f"\n--- 绝对阈值异常率 ---")
for thr in [690, 500, 300, 200, 100, 50]:
    p = (rul < thr).mean()
    trivial_f1 = 2 * p / (1 + p)
    print(f"  Cycles_to_WW<{thr}: p={p:.1%}, 全正F1={trivial_f1:.3f}")

print(f"\n--- 寿命占比异常率 ---")
max_ww_all = df.groupby("ESN")["Cycles_to_WW"].transform("max")
rul_pct = df["Cycles_to_WW"] / max_ww_all
for frac in [0.05, 0.10, 0.15, 0.20, 0.30]:
    p = (rul_pct < frac).mean()
    trivial_f1 = 2 * p / (1 + p)
    print(f"  寿命占比<{frac:.0%}: p={p:.1%}, 全正F1={trivial_f1:.3f}")

print(f"\n--- HPC_SV / HPT_SV 标签 ---")
for col in ["Cycles_to_HPC_SV", "Cycles_to_HPT_SV"]:
    r = df[col].dropna()
    p70_thr = np.percentile(r, 70)
    p90_thr = np.percentile(r, 90)
    p70_rate = (r < p70_thr).mean()
    p90_rate = (r < p90_thr).mean()
    tf70 = 2 * p70_rate / (1 + p70_rate)
    tf90 = 2 * p90_rate / (1 + p90_rate)
    print(f"  {col}: p70阈值={p70_thr:.0f}(p={p70_rate:.1%}, 全正F1={tf70:.3f}), p90阈值={p90_thr:.0f}(p={p90_rate:.1%}, 全正F1={tf90:.3f})")

print("\n" + "=" * 60)
print("HAI 22.04 攻击标签分析")
print("=" * 60)
csvs = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/train*.csv"))
print(f"train文件: {len(csvs)}")
dfs = [pd.read_csv(f) for f in csvs[:3]]
df_hai = pd.concat(dfs, ignore_index=True)
print(f"总行数: {len(df_hai)}, 列数: {len(df_hai.columns)}")
label_cols = [c for c in df_hai.columns if "attack" in c.lower() or "label" in c.lower()]
print(f"标签列: {label_cols}")
for lc in label_cols:
    vals = df_hai[lc].value_counts()
    p = df_hai[lc].sum() / len(df_hai) if df_hai[lc].dtype in ["int64", "float64", "bool"] else 0
    print(f"  {lc}: {dict(vals)}, 异常率={p:.2%}")

print("\n" + "=" * 60)
print("SKAB 标签分析")
print("=" * 60)
csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/*/*.csv"))
print(f"SKAB csv: {len(csvs)}")
for f in csvs[:8]:
    try:
        df_s = pd.read_csv(f, sep=",", index_col=0)
        label_cols = [c for c in df_s.columns if "anom" in c.lower()]
        fname = f.split("/")[-1]
        if label_cols:
            p = df_s[label_cols[0]].sum() / len(df_s) if df_s[label_cols[0]].dtype in ["int64", "bool", "float64"] else "?"
            print(f"  {fname}: {len(df_s)}行, {len(df_s.columns)}列, {label_cols}, 异常率={p}")
        else:
            print(f"  {fname}: {len(df_s)}行, {len(df_s.columns)}列, 无标签列")
    except Exception as e:
        print(f"  {f.split('/')[-1]}: ERROR {e}")

print("\n" + "=" * 60)
print("TEP 结构分析（RData）")
print("=" * 60)
try:
    import pyreadr
    rdata = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_Faulty_Testing.RData")
    for key in rdata:
        df_t = rdata[key]
        print(f"  {key}: {df_t.shape}, 列={list(df_t.columns[:10])}...")
        break
except ImportError:
    print("  pyreadr未安装，无法读取RData")
    print("  TEP标准结构: 52个变量(20测量+32操纵), 21个故障场景, 每场景960/500行")
