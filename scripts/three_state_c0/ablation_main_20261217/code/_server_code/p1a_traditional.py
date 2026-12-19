# -*- coding: utf-8 -*-
"""P1-A 传统参照（总方案§3.4）：MAD/PCA/KNN/LOF/OLS 各一套固定配置，确定性各计一次。
同窗同统计量（v2标签、1715/427健康窗、strict-stats）；KNN/LOF 840维；OLS逐点工况回归；
评价 p1a_eval 共同模块；阈值自身健康验证P99。CPU运行。
用法: python p1a_traditional.py --out-dir <P1A目录>
"""
import numpy as np, sys, io, os, json, time, argparse, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

def log(m): print(m, flush=True)
pa = argparse.ArgumentParser()
pa.add_argument("--out-dir", type=str, required=True)
args = pa.parse_args()
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)
W = 60; STR = 60
cfg_data = load_config(None, {"data.kind": "ncmapss",
                              "data.path": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5",
                              "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
labels_df, chk = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache_v2_p0a",
                               dataset="DS02", window_len=W, stride=STR)
assert chk.get("all_match"), chk
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
train_windows_all = []; val_windows = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    uw = [(X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)) for t in wt
          if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    val_windows.extend(uw[:nv]); train_windows_all.extend(uw[nv:])
assert (len(train_windows_all), len(val_windows)) == (1715, 427)
_tr = np.stack([xw for xw, _ in train_windows_all]).astype(np.float64)
_tc = np.stack([ww for _, ww in train_windows_all]).astype(np.float64)
mx = _tr.mean(axis=(0, 1)); sx = _tr.std(axis=(0, 1), ddof=0) + 1e-6
mw = _tc.mean(axis=0); sw = _tc.std(axis=0, ddof=0) + 1e-6
STATS_META = {"n_train_windows": 1715, "n_sample_points": 102900, "accum_dtype": "float64",
              "std_definition": "population(ddof=0)+1e-6", "sensor_reduce_axes": "(window,time)",
              "cond_reduce_axes": "(window,)", "channel_order": list(adapter.var_names()[0]),
              "cond_order": list(adapter.var_names()[1][:4]),
              "stats_sha256": hashlib.sha256(np.concatenate([mx, sx, mw, sw]).tobytes()).hexdigest(),
              "fit_after_split": True, "same_transform_train_val_test": True}

def norm(xw): return (xw - mx) / sx          # (60,14)
tr_n = np.stack([norm(xw) for xw, _ in train_windows_all])      # (1715,60,14)
va_n = np.stack([norm(xw) for xw, _ in val_windows])
test_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X = ud["X"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    test_data[u] = {"X": X, "wt": wt, "y": (wt + 1) >= t_s,
                    "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s)),
                    "Wm": ud["W"][:, :4]}
te_n = {u: np.stack([norm(test_data[u]["X"][t - W + 1:t + 1]) for t in test_data[u]["wt"]]) for u in TEST}
all_y = np.concatenate([test_data[u]["y"] for u in TEST])
all_yl = np.concatenate([test_data[u]["yl"] for u in TEST])
units_arr = np.concatenate([np.full(len(test_data[u]["wt"]), u) for u in TEST])
wt_arr = np.concatenate([test_data[u]["wt"] for u in TEST])
# 逐点工况（测试窗内逐行，OLS用）
te_cond_rows = {u: np.concatenate([test_data[u]["Wm"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in TEST}
tr_cond_rows = np.concatenate([adapter.load_unit(u)["W"][:, :4] for u in tu])  # 全训练机组行（OLS拟合用训练窗对应行）
# OLS 拟合仅用训练窗的逐点行
tr_rows = np.concatenate([xw for xw, _ in train_windows_all])                  # (102900,14)
tr_cond_for_rows = np.concatenate([np.repeat(ww[None, :], W, axis=0) for _, ww in train_windows_all])  # 窗均值逐点广播?
# 总方案：工况回归使用逐点工况 → 取训练窗内逐行真实工况
tr_cond_pt = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"][:, :4], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    uw = [t for t in wt if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    for t in uw[nv:]:
        tr_cond_pt.append(Wm[t - W + 1:t + 1])
tr_cond_pt = np.concatenate(tr_cond_pt)                                       # (102900,4)
assert len(tr_rows) == len(tr_cond_pt) == 102900

tr_flat = tr_n.reshape(len(tr_n), -1)                                          # (1715,840)
va_flat = va_n.reshape(len(va_n), -1)
te_flat = {u: te_n[u].reshape(len(te_n[u]), -1) for u in TEST}

def evaluate(name, val_scores, test_scores_by_u, cfg_extra):
    all_s = np.concatenate([test_scores_by_u[u] for u in TEST])
    EV = p1a_eval.full_eval(all_s, val_scores, all_y, all_yl, units_arr)
    tag = f"p1a_{name}"
    cfg = {"arm": name, "dataset": "DS02", "seed": None, "deterministic": True,
           "strict_stats": STATS_META, "label_version": "v2_hsrow_20261218",
           "train_windows": 1715, "val_windows": 427, "test_windows": int(len(all_y)),
           "threshold_p99": EV["threshold_p99"], "percentile_method": "linear", **cfg_extra}
    json.dump(cfg, open(f"{OD}/configs/{tag}.json", "w"), indent=2, default=str)
    np.savez(f"{OD}/raw_scores/{tag}.npz", scores=all_s, y=all_y, yl=all_yl,
             val_scores=val_scores, units=units_arr, wt=wt_arr)
    ps = {"arm": tag, "seed": None, "method": name, "composite5": EV["composite5"],
          "converged": True, "p1a_eval": EV, "strict_stats": STATS_META,
          "config_path": f"{OD}/configs/{tag}.json", "raw_score_path": f"{OD}/raw_scores/{tag}.npz"}
    json.dump(ps, open(f"{OD}/per_seed/{tag}.json", "w"), indent=2, default=str)
    json.dump(EV, open(f"{OD}/per_seed/{tag}.p1a_eval.json", "w"), indent=2, default=str)
    log(f"{name}: composite5={EV['composite5']} thr={EV['threshold_p99']:.6f}")

# MAD：逐通道训练点 median/MAD，窗均值 robust z 取通道 max
med = np.median(tr_rows, axis=0)
mad = np.median(np.abs(tr_rows - med), axis=0) * 1.4826 + 1e-6
def mad_score(n):  # n (n,60,14)
    rz = np.abs(n.mean(axis=1) - med) / mad
    return rz.max(axis=1)
evaluate("mad", mad_score(va_n), {u: mad_score(te_n[u]) for u in TEST},
         {"config": "per-channel median/MAD(1.4826) on 102900 train points; window-mean robust z, channel max"})

# PCA：840维标准化展平窗，n_components=10，重构MSE取通道max
pca = PCA(n_components=10, svd_solver="full")
pca.fit(tr_flat)
def pca_score(flat, n_win):
    rec = pca.inverse_transform(pca.transform(flat))
    mse = ((flat - rec) ** 2).reshape(n_win, W, 14).mean(axis=1)
    return mse.max(axis=1)
evaluate("pca", pca_score(va_flat, len(va_flat)), {u: pca_score(te_flat[u], len(te_flat[u])) for u in TEST},
         {"config": "PCA n_components=10 on 840-dim standardized flattened windows; recon MSE channel max",
          "explained_variance_ratio": pca.explained_variance_ratio_.tolist()})

# KNN：840维，k=5，到训练窗均距
knn = NearestNeighbors(n_neighbors=5).fit(tr_flat)
def knn_score(flat):
    d, _ = knn.kneighbors(flat)
    return d.mean(axis=1)
evaluate("knn", knn_score(va_flat), {u: knn_score(te_flat[u]) for u in TEST},
         {"config": "KNN k=5, 840-dim standardized flattened windows, mean distance to train"})

# LOF：840维，n_neighbors=20，novelty
lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(tr_flat)
def lof_score(flat):
    return -lof.score_samples(flat)
evaluate("lof", lof_score(va_flat), {u: lof_score(te_flat[u]) for u in TEST},
         {"config": "LOF n_neighbors=20 novelty on 840-dim; score=-score_samples"})

# OLS：逐通道对逐点工况(4维+截距)回归，窗均残差平方取通道max
Xc = np.column_stack([tr_cond_pt, np.ones(len(tr_cond_pt))])
coef = np.linalg.lstsq(Xc, tr_rows, rcond=None)[0]   # (5,14)
def ols_score(n, cond_rows):
    X = np.column_stack([cond_rows, np.ones(len(cond_rows))])
    pred = X @ coef
    resid = (n.reshape(-1, 14) - pred) ** 2
    return resid.reshape(len(n), W, 14).mean(axis=1).max(axis=1)
va_cond_pt = np.concatenate([np.repeat(ww[None, :], W, axis=0) for _, ww in val_windows])
# 验证窗逐点真实工况
va_cond_real = []
for u in tu:
    ud = adapter.load_unit(u); Wm, cyc = ud["W"][:, :4], ud["cyc"]
    wt = window_ends(ud["X"].shape[0], W, 1, STR)
    uw = [t for t in wt if t + 1 < len(cyc) and cyc[t + 1] < 3]
    nv = max(1, int(len(uw) * 0.2))
    for t in uw[:nv]:
        va_cond_real.append(Wm[t - W + 1:t + 1])
va_cond_real = np.concatenate(va_cond_real)
te_cond_real = {u: np.concatenate([test_data[u]["Wm"][t - W + 1:t + 1] for t in test_data[u]["wt"]]) for u in TEST}
evaluate("ols", ols_score(va_n, va_cond_real), {u: ols_score(te_n[u], te_cond_real[u]) for u in TEST},
         {"config": "OLS per-channel on pointwise condition(4+intercept), fit 102900 train points; window mean squared residual channel max",
          "coef_shape": list(coef.shape)})
log("TRADITIONAL_DONE")
