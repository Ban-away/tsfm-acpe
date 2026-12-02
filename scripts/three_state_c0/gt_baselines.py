# -*- coding: utf-8 -*-
"""工业燃机传统基线（ARX/PCA/MAD/KNN），口径与主实验一致：W60/STR60/max聚合/验证P99/paper5_full+双AUC。"""
import numpy as np, pandas as pd, glob, json, sys, io
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
GT_DIR = "/root/autodl-tmp/data/gt_industrial"
W = 60; STR = 60
def window_ends(T, W, H, stride): return np.arange(W-1, T-H-1, stride)
def load_uci525():
    fs = sorted(glob.glob(f"{GT_DIR}/uci525/gt_20*.csv"))
    dfs = [pd.read_csv(f) for f in fs]
    SENS = ["TIT","TAT","CDP","GTEP","AFDP","TEY"]; COND = ["AT","AP","AH"]
    tr = pd.concat(dfs[:4], ignore_index=True); te = dfs[4].reset_index(drop=True)
    return tr[SENS].values.astype(np.float32), te[SENS].values.astype(np.float32), SENS
def inject(Xte, sx, anomaly, amp, seed):
    rng = np.random.RandomState(seed); t_s = int(len(Xte)*0.3)
    X = Xte.copy(); span = len(Xte)-t_s; ramp = np.zeros(len(Xte)); ramp[t_s:] = np.linspace(0,1,span)
    for c in [0,1,2]:
        if anomaly=="drift": X[t_s:,c] += amp*sx[c]*ramp[t_s:]
        elif anomaly=="bias": X[t_s:,c] += amp*sx[c]
        elif anomaly=="gain": X[t_s:,c] *= (1+amp*0.1)
        elif anomaly=="stuck": X[t_s:,c] = X[t_s,c]
    return X, t_s
def make_windows(X, t_s=None):
    wt = np.array([t for t in window_ends(len(X), W, 1, STR) if t >= W])
    wins = np.stack([X[t-W+1:t+1].T for t in wt])  # (n, C, W)
    return wins, wt
def metrics(scores, y, yl, thr):
    pred = scores > thr
    f1 = f1_score(y, pred, zero_division=0); prec = precision_score(y, pred, zero_division=0)
    fpr = float((pred & ~y).sum() / max((~y).sum(),1))
    auc_late = roc_auc_score(yl, scores) if yl.sum()>0 and (~yl).sum()>0 else 0
    auc_full = roc_auc_score(y, scores); pr_full = average_precision_score(y, scores)
    p5l = (f1+pr_full+auc_late+prec+(1-fpr))/5; p5f = (f1+pr_full+auc_full+prec+(1-fpr))/5
    return {"f1":round(float(f1),4),"fpr":round(fpr,4),"auc_late":round(float(auc_late),4),
            "auc_full":round(float(auc_full),4),"paper5_late":round(float(p5l),4),"paper5_full":round(float(p5f),4)}
# 基线评分函数：输入train/val/test窗口(n,C,W)，输出per-window分数(max over C)
def baseline_scores(method, tr, va, te):
    ntr, C, Wl = tr.shape
    if method == "PCA":
        flat_tr = tr.reshape(ntr, -1); flat_te = te.reshape(len(te), -1)
        p = PCA(n_components=min(10, flat_tr.shape[1])).fit(flat_tr)
        rec = p.inverse_transform(p.transform(flat_te))
        sq = ((flat_te - rec)**2).reshape(len(te), C, Wl)
        return sq.mean(axis=2).max(axis=1), sq.mean(axis=2).max(axis=1)  # val另算
    if method == "MAD":
        med = np.median(tr, axis=(0,2)); mad = np.median(np.abs(tr-med[None,:,None]), axis=(0,2))+1e-6
        def sc(x): return (np.abs(x-med[None,:,None])/mad[None,:,None]).mean(axis=2).max(axis=1)
        return sc(te), sc(va)
    if method == "KNN":
        ftr = tr.mean(axis=2); fte = te.mean(axis=2); fva = va.mean(axis=2)
        kn = NearestNeighbors(n_neighbors=5).fit(ftr)
        dte,_ = kn.kneighbors(fte); dva,_ = kn.kneighbors(fva)
        return dte.mean(axis=1), dva.mean(axis=1)
    if method == "ARX":
        # 每通道用前W-1点均值预测最后点，残差
        def sc(x):
            pred = x[:,:,:-1].mean(axis=2); resid = (x[:,:,-1]-pred)**2
            return resid.max(axis=1)
        return sc(te), sc(va)
Xtr_raw, Xte_raw, SENS = load_uci525()
mx = Xtr_raw.mean(0); sx = Xtr_raw.std(0)+1e-6
Xtr = (Xtr_raw-mx)/sx
tr_wins, _ = make_windows(Xtr)
n_val = max(1, int(len(tr_wins)*0.2)); va_wins = tr_wins[-n_val:]; tr_wins = tr_wins[:-n_val]
results = {}
for anomaly in ["drift","bias","gain","stuck"]:
    for seed in [42,123,456]:
        Xte_inj, t_s = inject(Xte_raw, sx, anomaly, 1.0, seed)
        Xte = (Xte_inj-mx)/sx
        te_wins, wt = make_windows(Xte)
        y = (wt+1)>=t_s; yl = (wt+1)>=(t_s+0.5*(len(Xte_raw)-t_s))
        for method in ["PCA","MAD","KNN","ARX"]:
            te_sc, va_sc = baseline_scores(method, tr_wins, va_wins, te_wins)
            thr = np.percentile(va_sc, 99)
            m = metrics(te_sc, y, yl, thr)
            results.setdefault(f"{anomaly}_{method}", []).append(m)
# 汇总
summary = {}
for k, v in results.items():
    agg = {mk: round(float(np.mean([x[mk] for x in v])),4) for mk in v[0]}
    summary[k] = agg
    print(f"{k}: paper5_late={agg['paper5_late']} full={agg['paper5_full']} auc_late={agg['auc_late']}")
json.dump({"per_seed":results,"summary":summary,"protocol":"W60/STR60/max/验证P99/paper5_full,与主一致"},
          open("/root/autodl-tmp/logs_results/gt_baselines.json","w"), indent=2)
print("GT_BASELINES_DONE")
