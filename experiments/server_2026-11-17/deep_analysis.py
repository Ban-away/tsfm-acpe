# -*- coding: utf-8 -*-
import sys, io, os, json, numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(m): print(m, flush=True)

# 1. C-MAPSS FD002 log
log("=" * 60)
log("1. C-MAPSS FD002 log")
log("=" * 60)
os.system("tail -20 /root/autodl-tmp/logs_results/opt_cmapss_fd002.log 2>/dev/null | head -20")

# 2. HAI 20.07/21.03 数据
log("\n" + "=" * 60)
log("2. HAI 数据")
log("=" * 60)
os.system("find /root/autodl-tmp/data -iname '*hai*' -type d 2>/dev/null | head -5")
os.system("find /root/autodl-tmp/data/HAI_LogHub -name '*.csv' 2>/dev/null | head -10")

# 3. PHM2025 传感器相关性
log("\n" + "=" * 60)
log("3. PHM2025 传感器分析")
log("=" * 60)
try:
    df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
    log(f"Shape: {df.shape}")
    log(f"Columns: {list(df.columns)[:15]}...")
    label_cols = [c for c in df.columns if "cycle" in c.lower() or "rul" in c.lower() or "ww" in c.lower() or "sv" in c.lower()]
    log(f"Label cols: {label_cols}")
    sensor_cols = [c for c in df.columns if c not in label_cols and c not in ["engine_id","flight_cycle","asset_id","fault"] and df[c].dtype in ["float64","int64"]]
    if label_cols and sensor_cols:
        target = df[label_cols[0]]
        corrs = {s: abs(df[s].corr(target)) for s in sensor_cols if df[s].std() > 0}
        top_sensors = sorted(corrs.items(), key=lambda x: -x[1])[:15]
        log(f"\nTop-15 sensor correlations with {label_cols[0]}:")
        for s, r in top_sensors:
            log(f"  {s}: |r|={r:.4f}")
        n_good = sum(1 for _,r in top_sensors if r > 0.015)
        log(f"\nSensors with |r|>0.015: {n_good}/15")
except Exception as e:
    log(f"PHM2025 error: {e}")

# 4. UCI525 退化信号
log("\n" + "=" * 60)
log("4. UCI525 退化/异常信号分析")
log("=" * 60)
try:
    files = sorted([f for f in os.listdir("/root/autodl-tmp/data/real/UCI525") if f.endswith(".csv")])
    dfs = [pd.read_csv(f"/root/autodl-tmp/data/real/UCI525/{f}") for f in files]
    df = pd.concat(dfs, ignore_index=True)
    log(f"Shape: {df.shape}")
    log(f"Columns: {list(df.columns)}")
    for col in ["AT","AP","AH","AFDP","GTEP","TIT","TAT","TEY","CDP","CO","NOX"]:
        if col in df.columns:
            r = np.corrcoef(range(len(df)), df[col].values)[0,1]
            log(f"  {col}: time_trend_r={r:.4f}, std={df[col].std():.2f}")
    co_anom = (df["CO"] > df["CO"].mean() + 3*df["CO"].std()).sum()
    nox_anom = (df["NOX"] > df["NOX"].mean() + 3*df["NOX"].std()).sum()
    log(f"\nCO outliers(>3std): {co_anom}/{len(df)} = {co_anom/len(df)*100:.1f}%")
    log(f"NOX outliers(>3std): {nox_anom}/{len(df)} = {nox_anom/len(df)*100:.1f}%")
except Exception as e:
    log(f"UCI525 error: {e}")

# 5. SKAB per-type
log("\n" + "=" * 60)
log("5. SKAB per-type 完整分析")
log("=" * 60)
try:
    with open("/root/autodl-tmp/logs_results/skab_per_type.json") as f:
        r = json.load(f)
    good = sum(1 for v in r.values() if v.get("f1",0) > 0.5)
    bad = sum(1 for v in r.values() if v.get("f1",0) == 0)
    total = len(r)
    log(f"总场景: {total}, F1>0.5: {good}, F1=0: {bad}")
    log("\n各场景F1:")
    for k in sorted(r.keys(), key=lambda x: int(x.split(".")[0]) if x.split(".")[0].isdigit() else 999):
        v = r[k]
        log(f"  {k}: F1={v.get('f1',0):.4f} R={v.get('recall',0):.4f}")
except Exception as e:
    log(f"SKAB per-type error: {e}")

# 6. Zenodo 数据结构
log("\n" + "=" * 60)
log("6. Zenodo 数据结构")
log("=" * 60)
try:
    xl = pd.ExcelFile("/root/autodl-tmp/data/real/Zenodo22237139/Data_repository.xlsx")
    log(f"Sheets: {xl.sheet_names}")
    for s in xl.sheet_names:
        df = xl.parse(s)
        log(f"  {s}: {df.shape}, columns={list(df.columns)[:5]}...")
except Exception as e:
    log(f"Zenodo error: {e}")

# 7. E6 汇总
log("\n" + "=" * 60)
log("7. E6 TSB-AD 结果汇总")
log("=" * 60)
import glob
e6_files = glob.glob("/root/autodl-tmp/logs_results/e6_results_*.json")
all_pr = []
all_f1 = []
for jf in sorted(e6_files):
    try:
        with open(jf) as f:
            r = json.load(f)
        if isinstance(r, list):
            for item in r:
                if "pr_auc" in item: all_pr.append(item["pr_auc"])
                if "f1" in item: all_f1.append(item["f1"])
        elif isinstance(r, dict):
            if "results" in r:
                for item in r["results"]:
                    if "pr_auc" in item: all_pr.append(item["pr_auc"])
                    if "f1" in item: all_f1.append(item["f1"])
    except: pass
if all_pr:
    arr = np.array(all_pr)
    log(f"E6 PR-AUC: {arr.mean():.4f} +/- {arr.std():.4f} (n={len(arr)})")
    log(f"  min={arr.min():.4f}, max={arr.max():.4f}")
if all_f1:
    arr = np.array(all_f1)
    log(f"E6 F1: {arr.mean():.4f} +/- {arr.std():.4f} (n={len(arr)})")
    log(f"  F1=0: {(arr==0).sum()}, F1>0.5: {(arr>0.5).sum()}")

# 8. E2 DS04 s42 状态
log("\n" + "=" * 60)
log("8. E2 DS04 s42 状态")
log("=" * 60)
e2_dir = "/root/autodl-tmp/logs_results/E2_" + chr(0x8de8)+chr(0x5931)+chr(0x6548)+chr(0x6a21)+chr(0x5f0f)+chr(0x8fc1)+chr(0x79fb)
done = os.path.exists(os.path.join(e2_dir, "e2_DS04_to_DS02_seed42.json"))
log(f"Status: {'DONE' if done else 'RUNNING'}")
os.system(f"tail -5 '{e2_dir}/e2_DS04_to_DS02_seed42.log' 2>/dev/null | head -5")

# 9. GT-SysID 数据
log("\n" + "=" * 60)
log("9. GT-SysID 数据")
log("=" * 60)
os.system("find /root/autodl-tmp/data/GT-SysID -name '*.mat' 2>/dev/null | wc -l")
os.system("find /root/autodl-tmp/data/GT-SysID -name '*.mat' 2>/dev/null | head -5")

# 10. CWRU 数据
log("\n" + "=" * 60)
log("10. CWRU 数据")
log("=" * 60)
os.system("find /root/autodl-tmp/data/CWRU -name '*.mat' 2>/dev/null | wc -l")

log("\nDONE")
