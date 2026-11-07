# -*- coding: utf-8 -*-
"""SVM 多阈值 F1 公平性验证。

本方案用 P80 得 F1=0.861，SVM 用 P95 得 F1=0.704。
不同阈值不公平——必须算 SVM 在 P80-P99 每个阈值下的 F1。
如果 SVM 在 P80 下 F1 也高(>0.86)，则本方案优势不成立。
"""
import numpy as np, sys, io, os, json
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

W = 90; STR = 60
cfg = load_config(None, {"data.kind": "ncmapss",
                          "data.path": "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5",
                          "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]

# ---- 特征提取（stats_ext：均值+方差+斜率+min+max+range） ----
def extract_stats_ext(win):
    """win: (W, nc) -> 特征向量 (nc*6,)"""
    feats = []
    for c in range(win.shape[1]):
        col = win[:, c]
        feats.extend([
            np.mean(col), np.std(col),
            np.polyfit(np.arange(len(col)), col, 1)[0],  # 斜率
            np.min(col), np.max(col), np.max(col) - np.min(col)
        ])
    return np.array(feats)

# 训练集特征（健康段）
train_feats = []
for u in tu:
    ud = adapter.load_unit(u); X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            train_feats.append(extract_stats_ext(X[t - W + 1:t + 1]))
train_feats = np.array(train_feats)
log(f"训练特征: {train_feats.shape}")

# 归一化 + PCA(30)
scaler = StandardScaler()
train_feats_n = scaler.fit_transform(train_feats)
pca = PCA(n_components=30)
train_feats_pca = pca.fit_transform(train_feats_n)
log(f"PCA后: {train_feats_pca.shape}, 解释方差: {pca.explained_variance_ratio_.sum():.4f}")

# 训练 One-Class SVM (linear, nu=0.05) —— 最优配置
svm = OneClassSVM(kernel="linear", nu=0.05)
svm.fit(train_feats_pca)
log("SVM 训练完成")

# 测试集：原始 decision_function 分数（越大越异常）
all_scores = []; all_y = []; all_yl = []
unit_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X, cyc = ud["X"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    feats = np.array([extract_stats_ext(X[t - W + 1:t + 1]) for t in wt])
    feats_n = scaler.transform(feats)
    feats_pca = pca.transform(feats_n)
    # decision_function: 越大越异常
    scores = svm.decision_function(feats_pca)
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    yl = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    all_scores.extend(scores); all_y.extend(y); all_yl.extend(yl)
    unit_data[u] = {"scores": scores, "y": y, "wt": wt, "cyc": cyc, "t_s": t_s, "X_len": len(X)}

all_scores = np.array(all_scores); all_y = np.array(all_y)
all_yl = np.array(all_yl)

auc_l = roc_auc_score(all_yl, all_scores)
auc_f = roc_auc_score(all_y, all_scores)
log(f"\nSVM AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f}")

# ---- 多阈值 F1（P80-P99） ----
healthy = all_scores[all_y == False]
log(f"\n=== SVM 多阈值 F1（与本方案公平对比）===")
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
log(f"\n=== 公平性结论 ===")
log(f"  本方案最优: max_P80  F1=0.8614")
log(f"  SVM    最优: {best_config}      F1={best_f1:.4f}")
log(f"  差距: {0.8614 - best_f1:+.4f}")
if best_f1 < 0.8614:
    log("  ✅ 相同多阈值扫描下，本方案 F1 仍显著领先 SVM！")
else:
    log("  ⚠️ SVM 在某阈值下 F1 反超，需重新评估")

# 保存 SVM 多阈值结果
result = {"best_config": best_config, "best_f1": best_f1, "auc_late": auc_l, "auc_full": auc_f}
with open(f"{RES}/svm_multithr.json", "w") as f:
    json.dump(result, f, indent=2, default=str)
log("DONE")
