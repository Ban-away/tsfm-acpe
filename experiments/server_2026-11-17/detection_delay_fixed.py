# -*- coding: utf-8 -*-
"""检测延迟分析（修复广播错误）— 在N-CMAPSS DS02上。"""
import sys, io, os, json, numpy as np, h5py, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60
TEST_UNITS = [11, 14, 15, 20]

# 加载数据
with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"] == u; idx = np.where(mask)[0]; n = len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1

sensor_cols = [f"s{i}" for i in range(14)]

# 用正常段计算全局统计量（正确的广播shape）
train_data = df[df["unit"].isin([2,5,10,16,18])]
X_train = train_data[sensor_cols].values.astype(np.float32)
y_train = train_data["label"].values
X_normal = X_train[y_train == 0]
mx = X_normal.mean(axis=0)  # shape=(14,)
sx = X_normal.std(axis=0) + 1e-8  # shape=(14,)
med = np.median(X_normal, axis=0)  # shape=(14,)
mad = np.median(np.abs(X_normal - med), axis=0) + 1e-8  # shape=(14,)

delay_results = {}
log("=== 检测延迟分析 ===")
for u in TEST_UNITS:
    ud = df[df["unit"] == u].reset_index(drop=True)
    X_u = ud[sensor_cols].values.astype(np.float32)
    y_u = ud["label"].values
    dep_start = np.where(y_u == 1)[0]
    if len(dep_start) == 0:
        log(f"  Unit {u}: 无退化标记"); continue
    dep_start = dep_start[0]
    # 窗口化 + 逐窗口MAD分数
    scores = []; window_labels = []; window_starts = []
    for t in range(W-1, len(X_u), STR):
        win = X_u[t-W+1:t+1]  # (W, 14)
        win_norm = (win - mx) / sx  # 广播 (W,14)-(14,) = (W,14)
        score = np.mean(np.abs((win_norm - med) / mad))  # 标量
        scores.append(score)
        window_labels.append(1 if y_u[t-W+1:t+1].sum() > W//2 else 0)
        window_starts.append(t - W + 1)
    scores = np.array(scores)
    # 阈值
    normal_scores = np.array(scores)[np.array(window_labels) == 0]
    if len(normal_scores) == 0:
        thr = np.percentile(scores, 99)
    else:
        thr = np.percentile(normal_scores, 99)
    log(f"  Unit {u}: dep_start={dep_start}, windows={len(scores)}, thr={thr:.4f}")
    for k in [1, 3, 5]:
        alarm = np.zeros(len(scores))
        for i in range(k-1, len(scores)):
            if np.all(scores[i-k+1:i+1] > thr):
                alarm[i] = 1
        first_alarm = np.where(alarm == 1)[0]
        if len(first_alarm) > 0:
            alarm_step = window_starts[first_alarm[0]]
            delay = dep_start - alarm_step
            delay_results[f"u{u}_k{k}"] = {"delay": int(delay), "alarm": True, "alarm_step": int(alarm_step), "dep_start": int(dep_start)}
        else:
            delay_results[f"u{u}_k{k}"] = {"delay": None, "alarm": False, "dep_start": int(dep_start)}

with open(f"{OUT}/detection_delay.json", "w") as f:
    json.dump(delay_results, f, indent=2)
log("Done.")
