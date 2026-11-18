# -*- coding: utf-8 -*-
import numpy as np, json, sys, io
import pyreadr
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
print("=== TEP Leakage Check + Per-Scenario ===")
normal = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_FaultFree_Training.RData")
df_n = normal[list(normal.keys())[0]]
faulty = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_Faulty_Training.RData")
df_f = faulty[list(faulty.keys())[0]]
sensor_cols = [c for c in df_n.columns if c not in ["faultNumber","simulationRun","sample"]]
print(f"Normal: {df_n.shape}, Faulty: {df_f.shape}")
n_runs = set(df_n["simulationRun"].unique()); f_runs = set(df_f["simulationRun"].unique())
overlap = n_runs & f_runs
print(f"Run overlap: {len(overlap)} ({'LEAKAGE!' if overlap else 'OK, no leakage'})")
X_n = np.nan_to_num(df_n[sensor_cols].values.astype(np.float32))
mx = X_n.mean(0); sx = X_n.std(0)+1e-6
results = {}
for ft in sorted(df_f["faultNumber"].unique()):
    mask = df_f["faultNumber"]==ft
    X_ft = np.nan_to_num(df_f[mask][sensor_cols].values.astype(np.float32))
    residuals = np.abs((X_ft-mx)/sx).max(1)
    n_norm = min(480, len(X_ft))
    labels = np.zeros(len(X_ft)); labels[n_norm:] = 1
    if len(np.unique(labels))>1:
        pr = average_precision_score(labels, residuals)
        auc = roc_auc_score(labels, residuals)
        thr = np.percentile(residuals[:n_norm], 99)
        f1 = f1_score(labels, (residuals>thr).astype(int), zero_division=0)
    else: pr=auc=f1=0
    results[int(ft)] = {"pr_auc":round(pr,4),"auc":round(auc,4),"f1":round(f1,4),"n":len(X_ft)}
    print(f"  Fault {ft}: PR-AUC={pr:.4f} F1={f1:.4f}")
mean_pr = np.mean([r["pr_auc"] for r in results.values()])
print(f"\nMean PR-AUC={mean_pr:.4f}, Leakage={'YES' if overlap else 'NO'}")
with open("/root/autodl-tmp/logs_results/tep_per_scenario.json","w") as f:
    json.dump({"results":results,"leakage":bool(overlap),"mean_pr_auc":mean_pr},f,indent=2)
print("Done.")
