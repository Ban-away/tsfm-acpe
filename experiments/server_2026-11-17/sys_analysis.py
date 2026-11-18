# -*- coding: utf-8 -*-
import sys, io, os, json, numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

# 1. C-MAPSS FD002工况分析
log("=" * 70)
log("1. C-MAPSS FD002工况分析")
log("=" * 70)
data = []
with open("/root/autodl-tmp/data/C-MAPSS/train_FD002.txt") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            eng = int(parts[0]); cycle = int(parts[1])
            mach = float(parts[3]); alt = float(parts[4])
            sens = [float(x) for x in parts[5:26]]
            data.append([eng, cycle, alt, mach] + sens)
df = pd.DataFrame(data)
conditions = df.groupby([2, 3]).size().reset_index(name="count")
log(f"FD002: {len(df)} rows, {df[0].nunique()} engines")
log(f"Conditions (alt, mach):")
for _, row in conditions.iterrows():
    log(f"  alt={row[2]:.0f}, mach={row[3]:.2f}: {row['count']} rows ({row['count']/len(df)*100:.1f}%)")
log(f"Total conditions: {len(conditions)}")
eng_conditions = df.groupby(0)[[2,3]].apply(lambda x: len(x.groupby([2,3])))
log(f"Engines with >1 condition: {(eng_conditions > 1).sum()}/{df[0].nunique()}")

# 2. PHM2025传感器分析
log("\n" + "=" * 70)
log("2. PHM2025传感器相关性分析")
log("=" * 70)
df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
target = df["Cycles_to_WW"]
sensor_cols = [c for c in df.columns if "Sensed" in c and df[c].dtype in ["float64","int64"]]
corrs = {c: abs(df[c].corr(target)) for c in sensor_cols if df[c].std() > 0}
sorted_sensors = sorted(corrs.items(), key=lambda x: -x[1])
log("All sensor correlations:")
for s, r in sorted_sensors:
    log(f"  {s}: |r|={r:.4f}")

# 3. Zenodo per-turbine
log("\n" + "=" * 70)
log("3. Zenodo per-turbine数据")
log("=" * 70)
xl = pd.ExcelFile("/root/autodl-tmp/data/real/Zenodo3units/Data_repository.xlsx")
for s in xl.sheet_names:
    df = xl.parse(s)
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c], errors="coerce")
        except: pass
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64"]]
    log(f"  {s}: {len(df)} rows, {len(cols)} numeric cols")

# 4. 种子覆盖分析
log("\n" + "=" * 70)
log("4. 种子覆盖分析")
log("=" * 70)
import glob
for ds in ["uci525", "cmapss_fd002", "cmapss_fd003", "cmapss_fd004", "hai_2007", "hai_2103", "phm2025", "zenodo", "codlag"]:
    files = glob.glob(f"/root/autodl-tmp/logs_results/opt_{ds}*.json")
    log(f"  {ds}: {len(files)} seed(s)")

# 5. E2状态
log("\n" + "=" * 70)
log("5. E2 DS04状态")
log("=" * 70)
e2_dir = "/root/autodl-tmp/logs_results/E2_" + chr(0x8de8)+chr(0x5931)+chr(0x6548)+chr(0x6a21)+chr(0x5f0f)+chr(0x8fc1)+chr(0x79fb)
done = os.path.exists(os.path.join(e2_dir, "e2_DS04_to_DS02_seed42.json"))
log(f"Status: {'DONE' if done else 'RUNNING'}")
os.system(f"tail -3 '{e2_dir}/e2_DS04_to_DS02_seed42.log' 2>/dev/null | head -5")

# 6. GPU
log("\n=== GPU ===")
os.system("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader")

log("\nDONE")
