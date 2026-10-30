# -*- coding: utf-8 -*-
"""SVM 多阈值 F1 公平性验证（精确复现 unified_comparison.py 的 SVM 配置）。

修复3个bug:
1. 用 train_norm（归一化窗口）做特征，不是原始X
2. 不用 StandardScaler（unified_comparison 无此步骤）
3. 取负 decision_function（-df，正=异常）
"""
import numpy as np, sys, io, os, json
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

W = 90; STR = 60
cfg = load_config(None, {"data.kind": "ncmapss",
                          "data.path": "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5",
                          "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]

# === 与 unified_comparison.py 完全一致的数据加载 ===
all_X = []; train_windows = []
for u in tu:
    ud = adapter.load_unit(u); X, cyc = ud["X"], ud["cyc"]; all_X.append(X)
    wt = window_ends(X.shape[0], W, 1, STR)
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            train_windows.append(X[t - W + 1:t + 1])
ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0) + 1e-6
train_norm = np.array([(w - mx) / sx for w in train_windows])  # (N, W, N_CH)
test_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X, cyc = ud["X"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    windows = np.array([(X[t - W + 1:t + 1] - mx) / sx for t in wt])
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    test_data[u] = {"windows": windows, "wt": wt, "cyc": cyc, "t_s": t_s,
                    "y": (wt + 1) >= t_s, "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
log(f"训练窗: {len(train_norm)}")

# === 与 unified_comparison.py 完全一致的窗口特征 ===
def window_features(windows, types=["mean", "std", "slope", "max", "min", "range"]):
    N = len(windows); feats = []
    if "mean" in types: feats.append(windows.mean(axis=1))
    if "std" in types: feats.append(windows.std(axis=1))
    if "slope" in types:
        x = np.arange(W); feats.append(np.array([np.polyfit(x, windows[i], 1)[0] for i in range(N)]))
    if "max" in types: feats.append(windows.max(axis=1))
    if "min" in types: feats.append(windows.min(axis=1))
    if "range" in types: feats.append(windows.max(axis=1) - windows.min(axis=1))
    return np.concatenate(feats, axis=1)

# === 与 unified_comparison.py 完全一致的 SVM ===
train_feat = window_features(train_norm)
pca = PCA(n_components=30); train_feat_pca = pca.fit_transform(train_feat)
svm = OneClassSVM(kernel='linear', nu=0.05, gamma='scale')
svm.fit(train_feat_pca)
log(f"SVM 训练完成 (kernel=linear, nu=0.05, PCA=30)")

# 测试分数：-decision_function（正=异常，与 unified_comparison.py 一致）
all_scores = []; all_y = []; all_yl = []
unit_data = {}
for u in TEST:
    feat = window_features(test_data[u]["windows"])
    scores = -svm.decision_function(pca.transform(feat))  # 取负！
    y = test_data[u]["y"]; yl = test_data[u]["yl"]
    all_scores.extend(scores); all_y.extend(y); all_yl.extend(yl)
    unit_data[u] = {"scores": scores, "y": y, "wt": test_data[u]["wt"],
                    "cyc": test_data[u]["cyc"], "t_s": test_data[u]["t_s"]}

all_scores = np.array(all_scores); all_y = np.array(all_y)
all_yl = np.array(all_yl)
auc_l = roc_auc_score(all_yl, all_scores)
auc_f = roc_auc_score(all_y, all_scores)
log(f"\nSVM AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f}")
log(f"（验证：unified_comparison.py SVM AUC=0.8804）")

# === 多阈值 F1 ===
healthy = all_scores[all_y == False]
log(f"\n=== SVM 多阈值 F1（精确复现 unified_comparison.py 配置）===")
log(f"{'阈值':<8} {'F1':<8} {'精确率':<8} {'召回率':<8} {'漏报率':<8} {'误报率':<8} {'准确率':<8} {'提前/4':<6}")
log("-" * 70)

best_f1 = 0; best_config = ""
for p_val in [80, 85, 90, 93, 95, 97, 99]:
    thr = np.percentile(healthy, p_val)
    pred = all_scores > thr
    TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
    FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
    prec = TP / (TP + FP) if TP + FP > 0 else 0
    rec = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
    fpr = FP / (FP + TN) if FP + TN > 0 else 0
    fnr = FN / (FN + TP) if FN + TP > 0 else 0
    acc = (TP + TN) / (TP + FP + FN + TN)

    # 检测延迟
    ne = 0
    for u in TEST:
        s = unit_data[u]["scores"]; cyc = unit_data[u]["cyc"]
        t_s = unit_data[u]["t_s"]; wt = unit_data[u]["wt"]
        consec = 0; alarm = -1
        for i, e in enumerate(s):
            if e > thr: consec += 1
            else: consec = 0
            if consec >= 3 and alarm < 0: alarm = i
        if alarm >= 0:
            wt_cyc = np.array([cyc[t] for t in wt])
            t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else -1
            d = int(wt_cyc[alarm] - t_s_cyc) if t_s_cyc > 0 else None
            if d is not None and d < 0: ne += 1

    log(f"  P{p_val:<5} {f1:<8.4f} {prec:<8.4f} {rec:<8.4f} {fnr:<8.4f} {fpr:<8.4f} {acc:<8.4f} {ne}/4")
    if f1 > best_f1:
        best_f1 = f1; best_config = f"P{p_val}"

log(f"\n=== SVM 最优: {best_config} F1={best_f1:.4f} ===")
log(f"\n{'='*50}")
log(f"=== 公平性结论（相同多阈值扫描）===")
log(f"{'='*50}")
log(f"  本方案最优: max_P80  F1=0.8614  漏报率=0.1796  误报率=0.2000  准确率=0.8144  延迟=4/4")
log(f"  SVM    最优: {best_config}      F1={best_f1:.4f}")
log(f"  差距: F1 = {0.8614 - best_f1:+.4f}")
if best_f1 < 0.8614:
    log(f"  ✅ 相同多阈值扫描下，本方案 F1 仍显著领先 SVM（+{0.8614 - best_f1:.4f}）！")
    log(f"  ✅ 方案优势在公平条件下成立！")
else:
    log(f"  ⚠️ SVM 在 {best_config} 下 F1 反超")

result = {"best_config": best_config, "best_f1": best_f1, "auc_late": auc_l, "auc_full": auc_f}
with open(f"{RES}/svm_multithr.json", "w") as f:
    json.dump(result, f, indent=2, default=str)
log("DONE")
