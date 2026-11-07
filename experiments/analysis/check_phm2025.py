# -*- coding: utf-8 -*-
import pandas as pd, numpy as np, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

os.chdir("/root/autodl-tmp/data/PHM")

# 解压 test 数据
import zipfile
for zf in ["test_data.zip"]:
    if os.path.exists(f"/root/autodl-tmp/data/多机型验证/PHM2025_{zf}"):
        with zipfile.ZipFile(f"/root/autodl-tmp/data/多机型验证/PHM2025_{zf}") as z:
            z.extractall(".")

df = pd.read_csv("training_data.csv")
print("=== Training Data ===")
print("ESN:", sorted(df["ESN"].unique()))
print("Rows:", len(df))

for e in sorted(df["ESN"].unique()):
    ed = df[df["ESN"]==e].sort_values("Cycles_Since_New")
    n = len(ed)
    cmin = ed["Cycles_Since_New"].min()
    cmax = ed["Cycles_Since_New"].max()
    print(f"  ESN {e}: {n} rows, cyc {cmin}-{cmax}")
    
    if "Cycles_to_WW" in ed.columns:
        ww = ed["Cycles_to_WW"]
        print(f"    Cycles_to_WW: min={ww.min()}, max={ww.max()}, median={ww.median()}")
        for thr in [100, 500, 1000, 5000]:
            n_below = int((ww < thr).sum())
            onset = int(np.argmax(ww.values < thr)) if n_below > 0 else n
            print(f"    threshold {thr}: {n_below} below, onset=cyc {onset}")
    
    if "Cumulative_WWs" in ed.columns:
        cw = ed["Cumulative_WWs"]
        print(f"    Cumulative_WWs: min={cw.min()}, max={cw.max()}, >0 count={int((cw>0).sum())}")
        onset_cw = int(np.argmax(cw.values > 0)) if (cw > 0).any() else n
        print(f"    onset (Cumulative_WWs>0): cyc {onset_cw}")

# 检查 test 数据
for tf in os.listdir("."):
    if "test" in tf.lower() and tf.endswith(".csv"):
        print(f"\n=== {tf} ===")
        td = pd.read_csv(tf)
        print(f"  Rows: {len(td)}")
        if "ESN" in td.columns:
            print(f"  ESN: {sorted(td['ESN'].unique())}")
        print(f"  Columns: {list(td.columns[:10])}")

# 计算可用训练窗口数（不同 onset 策略）
print("\n=== 可用训练窗口 ===")
for e in sorted(df["ESN"].unique()):
    ed = df[df["ESN"]==e].sort_values("Cycles_Since_New")
    n = len(ed)
    # 用 Cycles_to_WW < median 作为 onset
    if "Cycles_to_WW" in ed.columns:
        ww = ed["Cycles_to_WW"]
        med = ww.median()
        onset = int(np.argmax(ww.values < med)) if (ww < med).any() else n // 2
    else:
        onset = n // 2
    
    # W=90, STRIDE=60
    n_windows_90 = max(0, (onset - 90) // 60 + 1) if onset > 90 else 0
    # W=60, STRIDE=40
    n_windows_60 = max(0, (onset - 60) // 40 + 1) if onset > 60 else 0
    print(f"  ESN {e}: onset={onset}, W=90 windows={n_windows_90}, W=60 windows={n_windows_60}")
