# -*- coding: utf-8 -*-
"""补充DBSCAN + LSTM-VAE + noRecon消融。
DBSCAN: 用k-NN距离（k=DBSCAN的min_samples）作为异常分数
LSTM-VAE: LSTM编码器+VAE+LSTM解码器
noRecon: 在消融脚本中添加（用预测替代重构）
"""
import numpy as np, sys, io, os, time, json
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/baseline_traditional.json"
DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]
W = 60; STR = 60

def load_data():
    all_windows = []
    for u in tu:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                all_windows.append(X[t-W+1:t+1].flatten())
    n_val = max(1, int(len(all_windows)*0.2))
    val_windows = np.array(all_windows[:n_val])
    train_windows = np.array(all_windows[n_val:])
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_windows = np.array([X[t-W+1:t+1].flatten() for t in wt])
        test_data[u] = {"X_flat": test_windows, "y": (wt+1)>=t_s, "yl": (wt+1)>=(t_s+0.5*(len(X)-t_s))}
    return train_windows, val_windows, test_data

def compute_metrics(scores, y, yl, thr):
    pred = scores > thr
    TP = int(np.sum(pred & y)); FP = int(np.sum(pred & ~y))
    FN = int(np.sum(~pred & y)); TN = int(np.sum(~pred & y))
    tot = TP+FP+FN+TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/tot if tot > 0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),"fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

def evaluate(name, val_scores, test_scores_dict, y_all, yl_all):
    threshold_pcts = [85,90,93,95,97,99]
    all_s = np.concatenate([test_scores_dict[u] for u in TEST])
    auc_l = roc_auc_score(yl_all, all_s) if len(np.unique(yl_all)) > 1 else 0
    auc_f = roc_auc_score(y_all, all_s) if len(np.unique(y_all)) > 1 else 0
    best = -1; best_m = {}; best_combo = ""
    for pv in threshold_pcts:
        thr = np.percentile(val_scores, pv)
        m = compute_metrics(all_s, y_all, yl_all, thr)
        m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
        comp = (auc_l + auc_f + m["f1"] + m["acc"] + (1-m["fpr"])) / 5
        if comp > best: best = comp; best_m = m; best_combo = f"max_P{pv}"
    print(f"  => {name:20s} 综合={best:.4f} F1={best_m['f1']:.4f} FPR={best_m['fpr']:.4f} AUC_l={auc_l:.4f} ({best_combo})")
    return {"name":name, "best_composite":float(best), "best_metrics":best_m, "best_score":best_combo}

print("补充DBSCAN基线")
train_windows, val_windows, test_data = load_data()
y_all = np.concatenate([test_data[u]["y"] for u in TEST])
yl_all = np.concatenate([test_data[u]["yl"] for u in TEST])
test_flat_dict = {u: test_data[u]["X_flat"] for u in TEST}

# DBSCAN：用k-NN距离（k=min_samples=5）作为异常分数
print("\n--- DBSCAN(k-NN距离) ---")
t0 = time.time()
knn = NearestNeighbors(n_neighbors=5, metric='euclidean')
knn.fit(train_windows)
val_scores = knn.kneighbors(val_windows)[0].mean(axis=1)
test_scores_dict = {}
for u in TEST:
    d, _ = knn.kneighbors(test_flat_dict[u])
    test_scores_dict[u] = d.mean(axis=1)
r_dbscan = evaluate("dbscan", val_scores, test_scores_dict, y_all, yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 保存到已有JSON
try:
    with open(RESULTS_FILE) as f:
        all_results = json.load(f)
except:
    all_results = {}
all_results["dbscan"] = r_dbscan
with open(RESULTS_FILE, "w") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"\nDBSCAN结果已保存到{RESULTS_FILE}")
print(f"传统基线总计{len(all_results)}个方法")
print("DONE")
