# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, json, glob, sys, io, os
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
print("=== SKAB Per-Fault-Type ===")
csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
results = {}
for f in csvs:
    df = pd.read_csv(f, sep=";"); fname = os.path.basename(f)
    cols = [c for c in df.columns if c not in ["datetime","anomaly","changepoint"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    y = df["anomaly"].fillna(0).astype(int).values
    if y.sum()==0: continue
    normal = X[y==0]; med = np.median(normal,0)
    mad = np.median(np.abs(normal-med),0)+1e-6
    scores = np.max(np.abs(X-med)/mad,1)
    thr = np.percentile(scores[y==0],99)
    pred = (scores>thr).astype(int)
    results[fname] = {"f1":round(f1_score(y,pred,zero_division=0),4),"recall":round(recall_score(y,pred,zero_division=0),4),"p":float(y.mean())}
    print(f"  {fname}: F1={results[fname]['f1']:.4f} R={results[fname]['recall']:.4f}")
with open("/root/autodl-tmp/logs_results/skab_per_type.json","w") as f: json.dump(results,f,indent=2)
print("\n=== Petrobras Baselines ===")
df = pd.read_csv(sorted(glob.glob("/root/autodl-tmp/data/Petrobras/*.csv"))[0])
sensor_cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
if len(sensor_cols)>14:
    var = np.var(df[sensor_cols].values.astype(np.float32),0)
    sensor_cols = [sensor_cols[i] for i in np.argsort(var)[-14:]]
X = np.nan_to_num(df[sensor_cols].values.astype(np.float32))
n=len(X); split=int(n*0.6); labels=np.zeros(n); labels[split:]=1
X_tr, y_tr = X[:split], labels[:split]; X_te, y_te = X[split:], labels[split:]
normal = X_tr[y_tr==0]
baselines = {}
for method in ["mad","pca","knn"]:
    if method=="mad":
        med=np.median(normal,0); mad=np.median(np.abs(normal-med),0)+1e-6
        scores=np.max(np.abs(X_te-med)/mad,1)
    elif method=="pca":
        k=min(5,normal.shape[1]); pca=PCA(n_components=k).fit(normal)
        scores=np.sqrt(np.mean((X_te-pca.inverse_transform(pca.transform(X_te)))**2,1))
    elif method=="knn":
        nbrs=NearestNeighbors(n_neighbors=5).fit(normal)
        scores=nbrs.kneighbors(X_te)[0].mean(1)
    thr=np.percentile(scores[y_te==0],99) if (y_te==0).sum()>0 else np.percentile(scores,99)
    pred=(scores>thr).astype(int)
    pr=average_precision_score(y_te,scores) if len(np.unique(y_te))>1 else 0
    f1=f1_score(y_te,pred,zero_division=0)
    baselines[method]={"pr_auc":round(pr,4),"f1":round(f1,4)}
    print(f"  {method}: PR-AUC={pr:.4f} F1={f1:.4f}")
with open("/root/autodl-tmp/logs_results/petrobras_baselines.json","w") as f: json.dump(baselines,f,indent=2)
print("Done.")
