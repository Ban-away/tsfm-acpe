# -*- coding: utf-8 -*-
import numpy as np, pandas as pd, json, os, sys, glob, io
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def residual_baseline(X_train, y_train, X_test, y_test, method="pca"):
    normal = X_train[y_train == 0]
    p = y_test.mean()
    if method == "pca":
        k = min(5, normal.shape[1])
        pca = PCA(n_components=k).fit(normal)
        recon = pca.inverse_transform(pca.transform(X_test))
        scores = np.sqrt(np.mean((X_test - recon)**2, axis=1))
    elif method == "knn":
        nn = min(50, len(normal))
        nbrs = NearestNeighbors(n_neighbors=5).fit(normal)
        dist, _ = nbrs.kneighbors(X_test)
        scores = dist.mean(axis=1)
    elif method == "mad":
        med = np.median(normal, axis=0)
        mad = np.median(np.abs(normal - med), axis=0) + 1e-6
        scores = np.max(np.abs(X_test - med) / mad, axis=1)
    
    thr = np.percentile(scores[y_test == 0], 99) if (y_test == 0).sum() > 0 else np.percentile(scores, 99)
    pred = (scores > thr).astype(int)
    
    pr = average_precision_score(y_test, scores) if len(np.unique(y_test)) > 1 else 0
    auc = roc_auc_score(y_test, scores) if len(np.unique(y_test)) > 1 else 0.5
    f1 = f1_score(y_test, pred, zero_division=0)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    fpr = float(np.mean(scores[y_test == 0] > thr)) if (y_test == 0).sum() > 0 else 0
    trivial_f1 = 2*p/(1+p) if p > 0 else 0
    return {"method": method, "pr_auc": round(pr,4), "auc": round(auc,4), "f1": round(f1,4),
            "precision": round(prec,4), "recall": round(rec,4), "fpr": round(fpr,4),
            "p": round(p,4), "trivial_f1": round(trivial_f1,4)}

# 加载数据
def load_skab():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    df = pd.concat([pd.read_csv(f, sep=";") for f in csvs], ignore_index=True)
    cols = [c for c in df.columns if c not in ["datetime","anomaly","changepoint"] and df[c].dtype in ["float64","int64","float32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    y = df["anomaly"].fillna(0).astype(int).values
    return X, y, "SKAB"

def load_hai():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/test*.csv"))
    df = pd.concat([pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in csvs], ignore_index=True)
    exclude = ["time","timestamp","date","label","attack","P1","P2"]
    cols = [c for c in df.columns if c.lower() not in exclude and df[c].dtype in ["float64","int64","float32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    if X.shape[1] > 14:
        idx = np.argsort(np.var(X, axis=0))[-14:]
        X = X[:, idx]
    y = (df["Attack"] > 0).astype(int).values if "Attack" in df.columns else np.zeros(len(X))
    return X, y, "HAI"

results = {}
for name, loader in [("skab", load_skab), ("hai", load_hai)]:
    try:
        X, y, ds = loader()
        n = len(X)
        split = int(n * 0.7)
        Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
        print(f"\n=== {ds}: {X.shape} p_test={yte.mean():.2%} ===")
        ds_results = {}
        for method in ["mad", "pca", "knn"]:
            r = residual_baseline(Xtr, ytr, Xte, yte, method)
            ds_results[method] = r
            print(f"  {method}: PR-AUC={r['pr_auc']} F1={r['f1']} R={r['recall']} P={r['precision']}")
        results[ds] = ds_results
    except Exception as e:
        print(f"  {name} ERROR: {e}")

with open("/root/autodl-tmp/logs_results/baselines_all.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print("\nSaved: /root/autodl-tmp/logs_results/baselines_all.json")
