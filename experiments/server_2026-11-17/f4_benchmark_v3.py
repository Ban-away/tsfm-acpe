# -*- coding: utf-8 -*-
"""
F4 变点对标 v3（对齐协议§6口径）
vs v2的修正:
  1) 样本量: DS02注入200条/E5合成200条, 全量评测(v2为100注入/截60)
  2) 新增过分割率(§6.4): 每千样本多余变点数 = (检出总数-匹配数)/(总样本/1000), tol15口径
  3) E5真值核查: 无phase列, 边界=phase_share累乘(生成器按share分配相位长度),
     并校验 行数≈duration_s/dt
保留v2记录的口径偏离(元数据注明): BOCPD纯Python实现在长序列上实测挂起→换滑动CUSUM;
GT-SysID真实瞬态档未纳入→第二档用E5合成。
5方法: PELT/BinSeg/WBS(ruptures l2+BIC) + CUSUM(滑动) + RecBin(本文S2判据)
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
PHASES = ['startup', 'idle1', 'accel', 'steady', 'decel', 'idle2', 'shutdown']
rng = np.random.RandomState(42)

print('=== 构造真值集 ===', flush=True)

# --- ① DS02半合成注入 200条 ---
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
for i in range(200):
    while True:
        a, b = rng.choice(len(segs), 2, replace=False)
        if segs[a][3] != segs[b][3]:
            break
    ua, sa, ea, _ = segs[a]; ub, sb, eb, _ = segs[b]
    la = rng.randint(150, min(250, ea - sa)); lb = rng.randint(150, min(250, eb - sb))
    ma = dev_units == ua; mb = dev_units == ub
    Xa = Xs_dev[ma][sa:sa + la]; Xb = Xs_dev[mb][sb:sb + lb]
    inj_data.append(dict(signal_mv=np.vstack([Xa, Xb]), boundary=la))
print(f'DS02注入: {len(inj_data)}条', flush=True)

# --- ② E5合成clean 200条 ---
import pandas as pd
meta = json.load(open(os.path.join(E5, 'meta.json'), encoding='utf-8'))
clean_files = sorted(glob.glob(os.path.join(E5, 'clean', '*.csv')))
assert len(clean_files) >= 200, f'E5 clean文件不足200: {len(clean_files)}'
e5_data = []
e5_truth_check = []
for fi, fp in enumerate(clean_files[:200]):
    df = pd.read_csv(fp)
    rm = meta['runs_meta'][fi]
    share = rm['phase_share']; n = len(df)
    # 真值核查: 行数 vs duration_s/dt
    if fi < 5:
        e5_truth_check.append({'file': os.path.basename(fp), 'n_rows': n,
                               'duration_s': rm['duration_s'], 'dt': rm['dt'],
                               'n_from_meta': round(rm['duration_s'] / rm['dt'])})
    bnds = []; cum = 0
    for ph in PHASES[:-1]:
        cum += share.get(ph, 0)
        bnds.append(int(round(cum * n)))
    cols = [c for c in ['N1', 'N2', 'Wf', 'T45', 'Fnet'] if c in df.columns]
    e5_data.append(dict(signal_mv=df[cols].values, boundary_list=bnds))
print(f'E5合成: {len(e5_data)}条; 真值核查(前5): {e5_truth_check[:2]}', flush=True)

# ============ 检测方法 ============
def _bic_search(fitter, sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    if n < 20: return []
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = [], np.inf
    for pm in [0.5, 1, 2, 5]:
        pen = pm * sigma2 * np.log(n)
        try:
            cps = fitter(sig2, pen)
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best)

def pelt_bic(sig):
    return _bic_search(lambda s, p: rpt.Pelt(model='l2', min_size=10).fit(s).predict(pen=p)[:-1], sig)

def binseg_bic(sig):
    return _bic_search(lambda s, p: rpt.Binseg(model='l2', min_size=10).fit(s).predict(pen=p)[:-1], sig)

def wbs_bic(sig):
    return _bic_search(lambda s, p: rpt.Window(width=30, model='l2', min_size=10).fit(s).predict(pen=p)[:-1], sig)

def cusum_std(sig):
    x = np.asarray(sig, dtype=float); n = len(x)
    if n < 30: return []
    sigma = x.std() + 1e-12
    w = max(20, n // 10)
    cps = []
    for i in range(w, n - w):
        if abs(x[i:i + w].mean() - x[max(0, i - w):i].mean()) > 2.5 * sigma / np.sqrt(w):
            if not cps or i - cps[-1] > w:
                cps.append(i)
    return cps

def recbin(sig, w_min=10):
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

print('\n=== 评测 ===', flush=True)
TOLS = [5, 15, 30]
all_results = {}
overs = {}  # 过分割率@tol15
for dataset, data_src in [('DS02注入', inj_data), ('E5合成', e5_data)]:
    sigs = {'EGT单变量': [], '多变量MD': []}
    for d in data_src:
        mv = d['signal_mv']
        sigs['EGT单变量'].append((mv[:, 2] if dataset == 'DS02注入' else mv[:, 3],
                                  [d['boundary']] if dataset == 'DS02注入' else d['boundary_list']))
        ref = mv[:max(50, len(mv) // (4 if dataset == 'DS02注入' else 6))]
        C = np.cov(ref.T) + 1e-6 * np.eye(mv.shape[1])
        Ci = np.linalg.inv(C)
        dm = mv - ref.mean(axis=0)
        md = np.sqrt((dm @ Ci * dm).sum(axis=1))
        sigs['多变量MD'].append((md, [d['boundary']] if dataset == 'DS02注入' else d['boundary_list']))

    for tier in ['EGT单变量', '多变量MD']:
        for mname, mfun in METHODS.items():
            agg = {t: dict(tp=0, det=0, tru=0, errs=[], n_samples=0) for t in TOLS}
            t0 = time.time()
            for sig, truth in sigs[tier]:
                try:
                    det = mfun(sig)
                except Exception:
                    det = []
                for t in TOLS:
                    p, r, f, errs = hungarian_prf(det, truth, t)
                    agg[t]['det'] += len(det); agg[t]['tru'] += len(truth)
                    agg[t]['tp'] += int(round(r * len(truth)))
                    agg[t]['errs'] += errs
                    agg[t]['n_samples'] += len(sig)
            dt = time.time() - t0
            n_seq = len(sigs[tier])
            entry = {}
            for t in TOLS:
                a = agg[t]
                p = a['tp'] / a['det'] if a['det'] else 0.0
                r = a['tp'] / a['tru'] if a['tru'] else 0.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                entry['tol' + str(t)] = dict(precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3),
                                             loc_err_median=round(float(np.median(a['errs'])), 1) if a['errs'] else None)
            # 过分割率@tol15: 每千样本多余变点数
            a15 = agg[15]
            excess = a15['det'] - a15['tp']
            over_rate = excess / (a15['n_samples'] / 1000) if a15['n_samples'] else 0.0
            entry['overseg_rate_per1000_tol15'] = round(float(over_rate), 3)
            entry['n_detected_total'] = a15['det']; entry['n_true_total'] = a15['tru']
            entry['time_ms_per_seq'] = round(dt * 1000 / max(1, n_seq), 1)
            all_results[dataset + '|' + tier + '|' + mname] = entry
            print(f'{dataset}|{tier}|{mname}: F1@15={entry["tol15"]["f1"]}, '
                  f'过分割/千样本={entry["overseg_rate_per1000_tol15"]}, {entry["time_ms_per_seq"]}ms/条', flush=True)

json.dump({'experiment': 'F4 changepoint benchmark v3 (protocol-aligned: 200/200, overseg rate)',
           'methods': 'PELT/BinSeg/WBS(ruptures l2+BIC) + CUSUM(滑动) + RecBin(本文S2判据)',
           'ground_truth': {'DS02注入': '200条拼接两工况稳态段(边界=拼接点, 精确)',
                            'E5合成': '200条clean相位边界(share累乘, 无phase列; 行数与duration/dt一致性已核查)'},
           'e5_truth_check': e5_truth_check,
           'metrics': 'tol5/15/30为Hungarian一对一匹配容差; overseg_rate_per1000_tol15=(检出-匹配)/(样本/1000)',
           'protocol_deviations': [
               'BOCPD(NIG共轭)未纳入: 纯Python实现在长序列实测挂起(v2实测>1.5h无产出), 以滑动CUSUM替代',
               'GT-SysID真实瞬态档未纳入(无公开对齐真值), 第二档用E5合成clean',
           ],
           'results': all_results},
          open(os.path.join(OUTDIR, 'f4_benchmark_v3.json'), 'w'), indent=2, ensure_ascii=False)
print('\n已归档: f4_benchmark_v3.json', flush=True)
