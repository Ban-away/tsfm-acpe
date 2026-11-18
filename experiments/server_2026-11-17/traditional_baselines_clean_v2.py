# -*- coding: utf-8 -*-
"""traditional_baselines_clean.py — W7: 传统基线（MAD/LOF/PCA/iForest/OCSVM）× 干净协议

与clean_runner.py同划分/同窗口/同传感器选择/同归一化/同先验P95阈值——首次为跨数据集提供同协议基线（P0-12）
运行于CPU。逐数据集输出：各方法primary(P95) + threshold_free指标。
"""
import numpy as np, sys, io, os, json, time, glob, argparse
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
PRIMARY_PCT = 95
N_S = 14

# ============ 数据加载（复刻clean_runner） ============
def load_fd(fd_num):
    fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
    rows = []
    with open(fp) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                eng = int(parts[0]); sens = [float(x) for x in parts[5:26]]
                rows.append([eng] + sens)
    df = pd.DataFrame(rows)
    eng_col = df.columns[0]; sensor_cols = list(df.columns[1:])
    var = df[sensor_cols].var()
    good = [c for c in sensor_cols if var[c] > 1e-8]
    groups = {}
    for eng in df[eng_col].unique():
        g = df[df[eng_col] == eng]
        Xg = np.nan_to_num(g[good].values.astype(np.float32))
        n = len(Xg)
        y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
        groups[eng] = (Xg, y)
    return groups, len(good), f"C-MAPSS FD00{fd_num} (engines={len(groups)})"

def load_skab():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    groups = {}
    for fp in csvs:
        df = pd.read_csv(fp, sep=";")
        cols = [c for c in df.columns if c not in ["datetime", "anomaly", "changepoint"]
                and df[c].dtype in ["float64", "int64", "float32", "int32"]]
        Xg = np.nan_to_num(df[cols].values.astype(np.float32))
        y = df["anomaly"].fillna(0).astype(int).values if "anomaly" in df.columns else np.zeros(len(df), dtype=int)
        groups[os.path.basename(fp)] = (Xg, y)
    return groups, len(cols), f"SKAB valve1 (files={len(groups)}, real labels)"

def load_uci525_noco():
    files = sorted(glob.glob("/root/autodl-tmp/data/real/UCI525/gt_201*.csv"))
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    co = df["CO"].values
    co_thr = np.percentile(co, 95)
    labels_full = (co > co_thr).astype(int)
    cols = [c for c in df.columns if c != "CO" and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    groups = {}
    for i, f in enumerate(files):
        n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
        Xg = np.nan_to_num(df[cols].values[n0:n1].astype(np.float32))
        groups[os.path.basename(f)] = (Xg, labels_full[n0:n1])
    return groups, len(cols), f"UCI525 no-CO (CO>P95 label, files={len(groups)})"

def load_zenodo(turbine_idx):
    xl = pd.ExcelFile("/root/autodl-tmp/data/real/Zenodo3units/Data_repository.xlsx")
    sheet = xl.sheet_names[turbine_idx]
    df = xl.parse(sheet)
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c], errors="coerce")
        except Exception: pass
    cols = [c for c in df.columns if df[c].dtype in ["float64", "int64", "float32", "int32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
    return {"series": (X, y)}, len(cols), f"Zenodo {sheet} (drift framing, {n} rows)"

def load_hai(version):
    base = f"/root/autodl-tmp/data/HAI_LogHub/hai-{version}"
    sep = ";" if version == "20.07" else ","
    train_files = sorted(glob.glob(f"{base}/train*.csv"))
    test_files = sorted(glob.glob(f"{base}/test*.csv"))
    train_df = pd.concat([pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in train_files], ignore_index=True)
    test_df = pd.concat([pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in test_files], ignore_index=True)
    exclude = ["time", "timestamp", "date", "label", "attack", "Attack", "anomaly", "P1", "P2"]
    cols = [c for c in train_df.columns if c not in exclude and train_df[c].dtype in ["float64", "int64", "float32", "int32"]]
    cols = [c for c in cols if c in test_df.columns]
    label_col = None
    for ctest in ["Attack", "attack", "label", "Label"]:
        if ctest in test_df.columns: label_col = ctest; break
    _san = lambda s: pd.to_numeric(s.astype(str).str.replace(chr(0), "", regex=False).str.strip(), errors="coerce")
    X_tr = np.nan_to_num(train_df[cols].apply(_san).values.astype(np.float32))
    X_te = np.nan_to_num(test_df[cols].apply(_san).values.astype(np.float32))
    if label_col is not None:
        y_te = (pd.to_numeric(test_df[label_col], errors="coerce").fillna(0).values > 0).astype(int)
    else:
        y_te = np.zeros(len(X_te), dtype=int)
    return {"train_0": (X_tr, np.zeros(len(X_tr), dtype=int)), "test_0": (X_te, y_te)}, len(cols), f"HAI {version}"

GROUP_LOADERS = {
    "fd001": lambda: load_fd(1), "fd002": lambda: load_fd(2), "fd003": lambda: load_fd(3), "fd004": lambda: load_fd(4),
    "skab": lambda: load_skab(), "uci525_noco": lambda: load_uci525_noco(),
    "zenodo_t1": lambda: load_zenodo(0), "zenodo_t2": lambda: load_zenodo(1), "zenodo_t3": lambda: load_zenodo(2),
    "hai_2204": lambda: load_hai("22.04"),
}
W_MAP = {"fd001": 60, "fd002": 30, "fd003": 60, "fd004": 30, "skab": 90,
         "uci525_noco": 60, "zenodo_t1": 30, "zenodo_t2": 15, "zenodo_t3": 15, "hai_2204": 30}
NS_MAP = {"fd001": 14, "fd002": 7, "fd003": 14, "fd004": 7, "skab": 8,
          "uci525_noco": 10, "zenodo_t1": 8, "zenodo_t2": 8, "zenodo_t3": 8, "hai_2204": 14}

def build_windows(Xg, yg, W, label_mode="majority"):
    ws, ls = [], []
    for t in range(W - 1, len(Xg), W):
        win = Xg[t - W + 1:t + 1]
        lab = 1 if yg[t - W + 1:t + 1].sum() > (W // 2 if label_mode == "majority" else 0) else 0
        ws.append(win.T); ls.append(lab)
    return ws, ls

def run_dataset(ds):
    W = W_MAP[ds]
    groups, n_feat, ds_name = GROUP_LOADERS[ds]()
    all_gw = {}
    for gname, (Xg, yg) in groups.items():
        ws, ls = build_windows(Xg, yg, W, "any" if ds == "uci525_noco" else "majority")
        if len(ws) > 0:
            all_gw[gname] = (ws, ls)
    gnames = list(all_gw.keys())
    if ds.startswith("fd"):
        n_tr = int(len(gnames) * 0.65)
        tr_items = []
        for g in gnames[:n_tr]:
            ws, ls = all_gw[g]
            tr_items += [(w, l) for w, l in zip(ws, ls) if l == 0]
        nv = int(len(tr_items) * 0.15)
        tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
        te_w = []
        for g in gnames[n_tr:]:
            ws, ls = all_gw[g]
            te_w += list(zip(ws, ls))
        split_mode = "engine_disjoint_65_35"
    elif ds == "skab":
        n_tr = int(len(gnames) * 0.75)
        tr_items = []
        for g in gnames[:n_tr]:
            ws, ls = all_gw[g]
            tr_items += [(w, l) for w, l in zip(ws, ls) if l == 0]
        nv = int(len(tr_items) * 0.15)
        tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
        te_w = []
        for g in gnames[n_tr:]:
            ws, ls = all_gw[g]
            te_w += list(zip(ws, ls))
        split_mode = "file_disjoint_75_25"
    elif ds == "uci525_noco":
        items = []
        for g in gnames:
            ws, ls = all_gw[g]
            items += list(zip(ws, ls))
        n = len(items); i1, i2 = int(n * 0.60), int(n * 0.75)
        tr_w = [(w, l) for w, l in items[:i1] if l == 0]
        va_w = [(w, l) for w, l in items[i1:i2] if l == 0]
        te_w = items[i2:]
        split_mode = "temporal_across_files_60_15_25"
    elif ds.startswith("hai"):
        tr_items = []
        for g in gnames:
            if g.startswith("train_"):
                ws, ls = all_gw[g]
                tr_items += list(zip(ws, ls))
        nv = int(len(tr_items) * 0.15)
        tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
        te_w = []
        for g in gnames:
            if g.startswith("test_"):
                ws, ls = all_gw[g]
                te_w += list(zip(ws, ls))
        split_mode = "hai_official_train_test"
    else:
        ws, ls = all_gw["series"]
        n = len(ws); i1, i2 = int(n * 0.55), int(n * 0.65)
        tr_w = [(w, l) for w, l in zip(ws[:i1], ls[:i1]) if l == 0]
        va_w = [(w, l) for w, l in zip(ws[i1:i2], ls[i1:i2]) if l == 0]
        te_w = list(zip(ws[i2:], ls[i2:]))
        split_mode = "temporal_55_10_35"
    if len(tr_w) < 5 or len(va_w) < 2 or len(te_w) < 5 or sum(l for _, l in te_w) < 2:
        return None
    # 传感器选择+归一化（train-only）
    tr_arr = np.array([w for w, _ in tr_w])
    n_feat_w = tr_arr.shape[1]
    N_S_ds = NS_MAP[ds]
    if n_feat_w > N_S_ds:
        varw = tr_arr.var(axis=(0, 2))
        keep = np.argsort(varw)[-N_S_ds:]
        def sel(w): return w[keep]
    else:
        def sel(w): return w
    tr_sel = np.array([sel(w) for w, _ in tr_w])
    mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6
    def prep(items):
        return np.array([((sel(w) - mx[:, None]) / sx[:, None]).T.reshape(-1) for w, _ in items])  # (n, W*N_S) 展平
    Xtr = prep(tr_w); Xva = prep(va_w); Xte = prep(te_w)
    yte = np.array([l for _, l in te_w])
    # MAD基线用二维窗口
    tr2 = np.array([sel(w) for w, _ in tr_w])  # (n, S, W)
    med = np.median(tr2, axis=(0, 2), keepdims=True)
    mad = np.median(np.abs(tr2 - med), axis=(0, 2), keepdims=True) + 1e-6

    def unified(scs, thr_mode="p95_val", extra=None):
        pr = average_precision_score(yte, scs) if len(set(yte)) > 1 else 0.0
        auc = roc_auc_score(yte, scs) if len(set(yte)) > 1 else 0.5
        out = {"pr_auc": round(float(pr), 4), "auc": round(float(auc), 4)}
        for pv in [95, 99]:
            if thr_mode == "p95_val":
                thr = np.percentile(scs_val, pv)
            pred = (scs > thr).astype(int)
            f1 = f1_score(yte, pred, zero_division=0); prec = precision_score(yte, pred, zero_division=0)
            rec = recall_score(yte, pred, zero_division=0)
            fpr = float(np.mean(scs[yte == 0] > thr)) if (yte == 0).sum() > 0 else 0
            out[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4),
                             "recall": round(float(rec), 4), "fpr": round(fpr, 4),
                             "score": round((f1 + pr + auc + prec + (1 - fpr)) / 5, 4)}
        return out

    results = {}
    # 1) MAD残差（窗口内最大标准化残差）
    te2 = np.array([sel(w) for w, _ in te_w]); va2 = np.array([sel(w) for w, _ in va_w])
    scs_val = np.nan_to_num((np.abs(va2 - med) / mad).max(axis=(1, 2)))
    scs = np.nan_to_num((np.abs(te2 - med) / mad).max(axis=(1, 2)))
    results["mad_resid"] = unified(scs)
    # 2) LOF（novelty）
    try:
        sub = Xtr if len(Xtr) <= 5000 else Xtr[np.random.RandomState(42).choice(len(Xtr), 5000, replace=False)]
        lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=4).fit(sub)
        scs_val = -lof.score_samples(Xva); scs = -lof.score_samples(Xte)
        results["lof"] = unified(scs)
    except Exception as e:
        results["lof"] = {"error": str(e)[:100]}
    # 3) PCA重构
    try:
        nc = min(16, Xtr.shape[1] - 1, len(Xtr) - 1)
        p = PCA(n_components=nc, random_state=42).fit(Xtr)
        scs_val = ((Xva - p.inverse_transform(p.transform(Xva))) ** 2).mean(1)
        scs = ((Xte - p.inverse_transform(p.transform(Xte))) ** 2).mean(1)
        results["pca_recon"] = unified(scs)
    except Exception as e:
        results["pca_recon"] = {"error": str(e)[:100]}
    # 4) IsolationForest
    try:
        iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=4).fit(Xtr)
        scs_val = -iso.score_samples(Xva); scs = -iso.score_samples(Xte)
        results["iforest"] = unified(scs)
    except Exception as e:
        results["iforest"] = {"error": str(e)[:100]}
    # 5) OCSVM
    try:
        sub = Xtr if len(Xtr) <= 5000 else Xtr[np.random.RandomState(42).choice(len(Xtr), 5000, replace=False)]
        oc = OneClassSVM(kernel="rbf", gamma="scale").fit(sub)
        scs_val = -oc.decision_function(Xva); scs = -oc.decision_function(Xte)
        results["ocsvm"] = unified(scs)
    except Exception as e:
        results["ocsvm"] = {"error": str(e)[:100]}
    return {"dataset": ds, "ds_name": ds_name, "W": W, "split": split_mode,
            "n_train": len(tr_w), "n_val": len(va_w), "n_test": len(te_w),
            "test_anomaly_ratio": round(float(yte.mean()), 4), "methods": results}

log("=== W7: 传统基线 × 干净协议 ===")
all_results = {}
for ds in ["fd001", "fd002", "fd003", "fd004", "skab", "uci525_noco", "zenodo_t1", "zenodo_t2", "zenodo_t3", "hai_2204"]:
    t0 = time.time()
    try:
        r = run_dataset(ds)
        if r is None:
            log(f"{ds}: 窗口不足，跳过")
            continue
        all_results[ds] = r
        best = max((v.get("P95", {}).get("score", -1), k) for k, v in r["methods"].items() if isinstance(v, dict))
        log(f"{ds}: {r['n_test']}测试窗(异常{r['test_anomaly_ratio']:.0%}), 5方法完成 ({time.time()-t0:.0f}s), P95最高={best[1]}:{best[0]:.3f}")
    except Exception as e:
        log(f"{ds}: 失败 {str(e)[:150]}")
with open(f"{OUT}/traditional_baselines_clean_v2.json", "w") as f:
    json.dump({"experiment": "W7: traditional baselines under CLEAN protocol (same split/window/normalization/P95 as mainline)",
               "protocol_note": "划分/窗口/传感器选择/归一化/先验P95全部复刻clean_runner.py——首次跨数据集同协议基线（P0-12回应）",
               "results": all_results}, f, indent=2)
log("Saved: traditional_baselines_clean_v2.json")
log("DONE")
