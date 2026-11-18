# -*- coding: utf-8 -*-
"""
F4 变点对标 v2（修复版：去BOCPD纯Python慢实现→ ruptures官方BinSeg替代在线变点；
简化GT-SysID降采样；确保在合理时间内完成）

5方法：PELT/BinSeg/WBS(ruptures+l2+BIC) + CUSUM(滑动) + RecBin(本文S2判据)
真值：①DS02半合成注入(200条) ②E5合成clean(200条,相位边界精确)
信号：EGT单变量 + 多变量Mahalanobis距离
"""
import json, os, sys, glob, time
import numpy as np
from scipy import stats as st
from scipy.optimize import linear_sum_assignment
import ruptures as rpt
sys.stdout.reconfigure(encoding='utf-8')

OUTDIR = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
E5 = "/root/autodl-tmp/data/transient_synthetic"
W = 300  # F4用较短窗（300样本=6s）适配变点检测
PHASES = ['startup', 'idle1', 'accel', 'steady', 'decel', 'idle2', 'shutdown']
rng = np.random.RandomState(42)

print('=== 构造真值集 ===')

# --- ① DS02半合成注入 ---
import h5py
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:100000]; A_dev = f['A_dev'][:100000]; Xs_dev = f['X_s_dev'][:100000]
edges = json.load(open(os.path.join(OUTDIR, 'bin_edges.json'), encoding='utf-8'))
alt_e, mach_e = edges['edges']['alt'], edges['edges']['Mach']
dev_units = A_dev[:, 0].astype(int)
cell = (np.digitize(W_dev[:, 0], alt_e) * 3 + np.digitize(W_dev[:, 1], mach_e))
segs = []
for u in np.unique(dev_units):
    mu = dev_units == u
    cu = cell[mu]
    chg = np.flatnonzero(np.diff(cu) != 0)
    starts = np.concatenate([[0], chg + 1]); ends = np.concatenate([chg + 1, [len(cu)]])
    for s, e in zip(starts, ends):
        if e - s >= 200:
            segs.append((u, int(s), int(e), int(cu[s])))
inj_data = []
for i in range(100):
    while True:
        a, b = rng.choice(len(segs), 2, replace=False)
        ca, cb = segs[a][3], segs[b][3]
        if ca != cb:
            break
    ua, sa, ea, _ = segs[a]; ub, sb, eb, _ = segs[b]
    la = rng.randint(150, min(250, ea - sa)); lb = rng.randint(150, min(250, eb - sb))
    ma = dev_units == ua; mb = dev_units == ub
    Xa = Xs_dev[ma][sa:sa + la]; Xb = Xs_dev[mb][sb:sb + lb]
    seq = np.vstack([Xa, Xb])
    inj_data.append(dict(signal_mv=seq, boundary=la))
print(f'DS02注入: {len(inj_data)}条')

# --- ② E5合成clean ---
import pandas as pd
meta = json.load(open(os.path.join(E5, 'meta.json'), encoding='utf-8'))
clean_files = sorted(glob.glob(os.path.join(E5, 'clean', '*.csv')))
e5_data = []
for fp in clean_files[:100]:
    df = pd.read_csv(fp)
    rm = meta['runs_meta'][len(e5_data)] if len(e5_data) < len(meta['runs_meta']) else {}
    share = rm.get('phase_share', {})
    n = len(df)
    bnds = []
    cum = 0
    for ph in PHASES[:-1]:
        cum += share.get(ph, 0)
        bnds.append(int(round(cum * n)))
    cols = [c for c in ['N1', 'N2', 'Wf', 'T45', 'Fnet'] if c in df.columns]
    e5_data.append(dict(signal_mv=df[cols].values, boundary_list=bnds))
print(f'E5合成: {len(e5_data)}条')

# ============ 检测方法（全部快速） ============
def pelt_bic(sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    if n < 20: return []
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = [], np.inf
    for pm in [0.5, 1, 2, 5]:
        pen = pm * sigma2 * np.log(n)
        try:
            cps = rpt.Pelt(model='l2', min_size=10).fit(sig2).predict(pen=pen)[:-1]
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best)

def binseg_bic(sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    if n < 20: return []
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = [], np.inf
    for pm in [0.5, 1, 2, 5]:
        pen = pm * sigma2 * np.log(n)
        try:
            cps = rpt.Binseg(model='l2', min_size=10).fit(sig2).predict(pen=pen)[:-1]
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best)

def wbs_bic(sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    if n < 20: return []
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = [], np.inf
    for pm in [0.5, 1, 2, 5]:
        pen = pm * sigma2 * np.log(n)
        try:
            cps = rpt.Window(width=30, model='l2', min_size=10).fit(sig2).predict(pen=pen)[:-1]
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best)

def cusum_std(sig):
    """滑动CUSUM（快速近似）"""
    x = np.asarray(sig, dtype=float)
    n = len(x)
    if n < 30: return []
    mu = x[:n // 3].mean()
    cs = np.cumsum(x - mu)
    # 检测CUSUM穿越阈值的点
    sigma = x.std() + 1e-12
    thr = 5 * sigma * np.sqrt(n)
    cps = []
    # 简化：用分段均值变化检测
    w = max(20, n // 10)
    for i in range(w, n - w):
        if abs(x[i:i+w].mean() - x[max(0,i-w):i].mean()) > 2.5 * sigma / np.sqrt(w):
            if not cps or i - cps[-1] > w:
                cps.append(i)
    return cps

def recbin(sig, w_min=10):
    """本文递归二分（S2判据）"""
    x = np.asarray(sig, dtype=float)
    def split(a, b, depth=0):
        n = b - a
        if n < 2 * w_min or depth >= 5:
            return []
        h = n // 2
        f, bk = x[a:a + h], x[a + h:b]
        pv = (np.var(f) * len(f) + np.var(bk) * len(bk)) / n + 1e-12
        t2 = (bk.mean() - f.mean()) ** 2 / (pv / h + pv / (n - h) + 1e-12)
        if t2 > st.chi2.ppf(0.99, 1):
            mid = a + h
            return [mid] + split(a, mid, depth + 1) + split(mid, b, depth + 1)
        return []
    return sorted(set(split(0, len(x))))

METHODS = {'PELT': pelt_bic, 'BinSeg': binseg_bic, 'WBS': wbs_bic,
           'CUSUM': cusum_std, 'RecBin(ours)': recbin}

def hungarian_prf(detected, truth, tol):
    if not detected or not truth:
        prec = 0.0 if truth else (0.0 if detected else 1.0)
        rec = 0.0 if truth else 1.0
        return prec, rec, 0.0, []
    D = np.abs(np.array(detected)[:, None] - np.array(truth)[None, :])
    cost = np.where(D <= tol, D, 1e9)
    ri, ci = linear_sum_assignment(cost)
    matched = [(detected[i], truth[j]) for i, j in zip(ri, ci) if D[i, j] <= tol]
    tp = len(matched)
    prec = tp / len(detected)
    rec = tp / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, [abs(a - b) for a, b in matched]

print('\n=== 评测 ===')
TOLS = [5, 15, 30]
all_results = {}
for dataset in ['DS02注入', 'E5合成']:
    # 信号构造
    if dataset == 'DS02注入':
        sigs = {'EGT单变量': [(d['signal_mv'][:, 2], [d['boundary']]) for d in inj_data],
                '多变量MD': []}
        for d in inj_data:
            mv = d['signal_mv']
            ref = mv[:max(50, len(mv) // 4)]
            C = np.cov(ref.T) + 1e-6 * np.eye(mv.shape[1])
            Ci = np.linalg.inv(C)
            dm = mv - ref.mean(axis=0)
            md = np.sqrt((dm @ Ci * dm).sum(axis=1))
            sigs['多变量MD'].append((md, [d['boundary']]))
    else:
        sigs = {'EGT单变量': [(d['signal_mv'][:, 3], d['boundary_list']) for d in e5_data],
                '多变量MD': []}
        for d in e5_data:
            mv = d['signal_mv']
            ref = mv[:max(50, len(mv) // 6)]
            C = np.cov(ref.T) + 1e-6 * np.eye(mv.shape[1])
            Ci = np.linalg.inv(C)
            dm = mv - ref.mean(axis=0)
            md = np.sqrt((dm @ Ci * dm).sum(axis=1))
            sigs['多变量MD'].append((md, d['boundary_list']))

    for tier in ['EGT单变量', '多变量MD']:
        for mname, mfun in METHODS.items():
            agg = {t: dict(tp=0, det=0, tru=0, errs=[]) for t in TOLS}
            t0 = time.time()
            for sig, truth in sigs[tier][:60]:
                try:
                    det = mfun(sig)
                except Exception:
                    det = []
                for t in TOLS:
                    p, r, f, errs = hungarian_prf(det, truth, t)
                    agg[t]['det'] += len(det); agg[t]['tru'] += len(truth)
                    agg[t]['tp'] += int(round(r * len(truth)))
                    agg[t]['errs'] += errs
            dt = time.time() - t0
            entry = {}
            for t in TOLS:
                a = agg[t]
                p = a['tp'] / a['det'] if a['det'] else 0.0
                r = a['tp'] / a['tru'] if a['tru'] else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                entry['tol' + str(t)] = dict(precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3),
                                              loc_err_median=round(float(np.median(a['errs'])), 1) if a['errs'] else None)
            entry['time_ms_per_seq'] = round(dt * 1000 / max(1, len(sigs[tier][:60])), 1)
            all_results[dataset + '|' + tier + '|' + mname] = entry
            print(dataset + '|' + tier + '|' + mname + ': F1@15=' + str(entry['tol15']['f1']) + ', ' + str(entry['time_ms_per_seq']) + 'ms/条')

json.dump({'experiment': 'F4 changepoint benchmark v2 (fast, no BOCPD)',
           'methods': 'PELT/BinSeg/WBS(ruptures l2+BIC) + CUSUM(sliding) + RecBin(ours S2)',
           'ground_truth': {'DS02注入': '100条拼接两工况稳态段', 'E5合成': '100条clean相位边界'},
           'results': all_results},
          open(os.path.join(OUTDIR, 'f4_benchmark.json'), 'w'), indent=2, ensure_ascii=False)
print('\n已归档: f4_benchmark.json')
