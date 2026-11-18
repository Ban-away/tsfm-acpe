# -*- coding: utf-8 -*-
"""5.2节基线对比 + 5.6节检测延迟 — 在N-CMAPSS DS02 C0配置上。"""
import sys, io, os, json, time, numpy as np
import h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60
# C0测试机组
TEST_UNITS = [11, 14, 15, 20]
TRAIN_UNITS = [2, 5, 10, 16, 18]  # 前60%

# === 加载N-CMAPSS DS02 ===
def load_ncmapss():
    with h5py.File(H5, "r") as f:
        A = f["A_dev"][:]  # [unit, cycle, Fc, hs]
        X_s = f["X_s_dev"][:]  # 传感器 (N, 14)
        T = f["T_dev"][:]  # 退化参数
    df = pd.DataFrame({
        "unit": A[:,0].astype(int),
        "cycle": A[:,1].astype(int),
        "Fc": A[:,2].astype(int),
        "hs": A[:,3].astype(int),
    })
    for i in range(X_s.shape[1]):
        df[f"s{i}"] = X_s[:, i]
    # 退化标签：每台发动机后30%标为异常
    df["label"] = 0
    for u in df["unit"].unique():
        mask = df["unit"] == u
        idx = np.where(mask)[0]
        n = len(idx)
        df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
    return df

log("Loading N-CMAPSS DS02...")
df = load_ncmapss()
log(f"Total: {len(df)} rows, {df['unit'].nunique()} units, sensors={14}")
sensor_cols = [f"s{i}" for i in range(14)]

# === 窗口化 ===
def make_windows(df, units, W, STR):
    windows = []; labels = []
    for u in units:
        ud = df[df["unit"] == u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32)
        y = ud["label"].values
        for t in range(W-1, len(X), STR):
            windows.append(X[t-W+1:t+1])
            labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

log("Making windows...")
X_train, y_train = make_windows(df, TRAIN_UNITS, W, STR)
X_test, y_test = make_windows(df, TEST_UNITS, W, STR)
log(f"Train: {X_train.shape}, normal={(y_train==0).sum()}, anomaly={(y_train==1).sum()}")
log(f"Test: {X_test.shape}, normal={(y_test==0).sum()}, anomaly={(y_test==1).sum()}")

# 只用正常窗口训练
X_train_normal = X_train[y_train == 0]
# 展平为2D用于传统方法
X_train_2d = X_train_normal.reshape(len(X_train_normal), -1)
X_test_2d = X_test.reshape(len(X_test), -1)

# 归一化
mx = X_train_normal.mean(axis=(0,1))
sx = X_train_normal.std(axis=(0,1)) + 1e-6
X_train_norm = (X_train_normal - mx) / sx
X_test_norm = (X_test - mx) / sx
X_train_2d_norm = X_train_norm.reshape(len(X_train_norm), -1)
X_test_2d_norm = X_test_norm.reshape(len(X_test), -1)

# === 阈值从验证集(正常段)计算 ===
val_scores_all = {}

def eval_method(name, scores, y_true, thr_percentile=None):
    if thr_percentile is None:
        # 用正常段99分位数作为阈值
        normal_scores = scores[y_true == 0]
        thr = np.percentile(normal_scores, 99)
    else:
        thr = thr_percentile
    pred = (scores > thr).astype(int)
    if len(np.unique(y_true)) > 1:
        pr = average_precision_score(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        f1 = f1_score(y_true, pred, zero_division=0)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        fpr = float(np.mean(scores[y_true==0] > thr)) if (y_true==0).sum() > 0 else 0
        score = (f1 + pr + auc + prec + (1-fpr)) / 5
        result = {"method":name, "f1":round(f1,4), "pr_auc":round(pr,4), "auc":round(auc,4),
                  "precision":round(prec,4), "recall":round(rec,4), "fpr":round(fpr,4), "score":round(score,4)}
        log(f"  {name}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
        return result
    return {"method":name}

results = {}

# ==================== 传统基线 ====================
log("\n=== 传统基线 ===")
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

# KNN (已有但重新跑)
from sklearn.neighbors import NearestNeighbors
log("KNN...")
nn = NearestNeighbors(n_neighbors=5).fit(X_train_2d_norm)
dist, _ = nn.kneighbors(X_test_2d_norm)
scores_knn = dist.mean(axis=1)
results["knn"] = eval_method("knn", scores_knn, y_test)

# LOF
log("LOF...")
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X_train_2d_norm)
scores_lof = -lof.score_samples(X_test_2d_norm)
results["lof"] = eval_method("lof", scores_lof, y_test)

# IQR
log("IQR...")
q1 = np.percentile(X_train_2d_norm, 25, axis=0)
q3 = np.percentile(X_train_2d_norm, 75, axis=0)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
scores_iqr = np.sum((X_test_2d_norm < lower) | (X_test_2d_norm > upper), axis=1).astype(float)
results["iqr"] = eval_method("iqr", scores_iqr, y_test)

# z-score
log("z-score...")
z_mean = X_train_2d_norm.mean(axis=0)
z_std = X_train_2d_norm.std(axis=0)
scores_z = np.mean(np.abs((X_test_2d_norm - z_mean) / (z_std + 1e-8)), axis=1)
results["zscore"] = eval_method("zscore", scores_z, y_test)

# Isolation Forest
log("IsolationForest...")
iso = IsolationForest(n_estimators=100, random_state=42, contamination=0.1).fit(X_train_2d_norm)
scores_iso = -iso.score_samples(X_test_2d_norm)
results["iforest"] = eval_method("iforest", scores_iso, y_test)

# OCSVM
log("OCSVM...")
ocsvm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(X_train_2d_norm[:1000])  # 采样加速
scores_ocsvm = -ocsvm.score_samples(X_test_2d_norm)
results["ocsvm"] = eval_method("ocsvm", scores_ocsvm, y_test)

# MAD (已有)
log("MAD...")
med = np.median(X_train_2d_norm, axis=0)
mad = np.median(np.abs(X_train_2d_norm - med), axis=0) + 1e-8
scores_mad = np.mean(np.abs((X_test_2d_norm - med) / mad), axis=1)
results["mad"] = eval_method("mad", scores_mad, y_test)

# PCA (已有)
log("PCA...")
from sklearn.decomposition import PCA
pca = PCA(n_components=5).fit(X_train_2d_norm)
X_test_pca = pca.transform(X_test_2d_norm)
X_test_recon = pca.inverse_transform(X_test_pca)
scores_pca = np.mean((X_test_2d_norm - X_test_recon) ** 2, axis=1)
results["pca"] = eval_method("pca", scores_pca, y_test)

# 保存传统基线
with open(f"{OUT}/baselines_traditional_ncmapss.json", "w") as f:
    json.dump(results, f, indent=2)
log(f"\n传统基线完成，保存到 baselines_traditional_ncmapss.json")

# ==================== 检测延迟分析 ====================
log("\n=== 检测延迟分析 ===")
# 用MAD分数（最简单的基线）在4台测试机组上分析延迟
delay_results = {}
for u in TEST_UNITS:
    ud = df[df["unit"] == u].reset_index(drop=True)
    X_u = ud[sensor_cols].values.astype(np.float32)
    y_u = ud["label"].values
    # 找退化起始点
    degradation_start = np.where(y_u == 1)[0]
    if len(degradation_start) == 0:
        log(f"  Unit {u}: 无退化标记")
        continue
    dep_start = degradation_start[0]
    # 窗口化
    windows_u = []; labels_u = []
    for t in range(W-1, len(X_u), STR):
        windows_u.append(X_u[t-W+1:t+1])
        labels_u.append(1 if y_u[t-W+1:t+1].sum() > W//2 else 0)
    windows_u = np.array(windows_u)
    # 计算MAD分数
    w_flat = windows_u.reshape(len(windows_u), -1)
    w_norm = (w_flat - mx) / sx
    scores_u = np.mean(np.abs((w_norm - med.reshape(1,-1)) / mad.reshape(1,-1)), axis=1)
    # 阈值
    thr = np.percentile(scores_u[labels_u == 0] if len(labels_u) > 0 and (np.array(labels_u)==0).sum() > 0 else scores_u, 99)
    # k=1,3,5连续告警
    for k in [1, 3, 5]:
        alarm = np.zeros(len(scores_u))
        for i in range(k-1, len(scores_u)):
            if np.all(scores_u[i-k+1:i+1] > thr):
                alarm[i] = 1
        first_alarm = np.where(alarm == 1)[0]
        if len(first_alarm) > 0:
            delay = dep_start - first_alarm[0] * STR
            delay_results[f"u{u}_k{k}"] = {"delay": int(delay), "alarm": True, "first_alarm_step": int(first_alarm[0]*STR)}
        else:
            delay_results[f"u{u}_k{k}"] = {"delay": None, "alarm": False}
    log(f"  Unit {u}: dep_start={dep_start}, k=1 delay={delay_results[f'u{u}_k1']['delay']}")

with open(f"{OUT}/detection_delay.json", "w") as f:
    json.dump(delay_results, f, indent=2)
log("检测延迟完成，保存到 detection_delay.json")

log("\nALL DONE.")
