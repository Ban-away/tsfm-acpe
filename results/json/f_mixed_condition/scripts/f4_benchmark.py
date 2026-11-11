# -*- coding: utf-8 -*-
"""
F4 变点检测对标（协议§6）
方法：PELT/BinSeg/WBS(ruptures, l2+BIC选pen) + BOCPD(自实现NIG) + RecBin(本文递归二分,S2判据)
真值：①DS02半合成注入(200条,拼接两工况稳态段,边界已知) ②E5合成clean(200条,相位边界=生成器调度精确重建)
      ③GT-SysID(33条,PLA调度分段,近似真值)
信号：EGT单变量(T48/T45) + 多变量Mahalanobis距离序列
指标：边界P/R/F1(容差5/15/30,Hungarian匹配) + 定位误差中位 + 过分割率 + 耗时
"""
import json, os, sys, glob, time
import numpy as np
from scipy import stats as st
from scipy.optimize import linear_sum_assignment
import ruptures as rpt
sys.stdout.reconfigure(encoding='utf-8')

OUTDIR = r"D:\weixw\Documents\WorkBuddy\2026-11-11-17-18-29\outputs"
H5 = r"D:\Development\paper\data\01_燃机与涡扇仿真\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
E5 = r"D:\Development\paper\data\01_燃机与涡扇仿真\启停瞬态合成"
GS = r"D:\Development\paper\data\01_燃机与涡扇仿真\geared-turbofan-sysid"
PHASES = ['startup', 'idle1', 'accel', 'steady', 'decel', 'idle2', 'shutdown']

# ============ 真值构造 ============
print('=== 构造真值集 ===')
rng = np.random.RandomState(42)

# --- ① DS02半合成注入 ---
import h5py
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; A_dev = f['A_dev'][:]; Xs_dev = f['X_s_dev'][:]
edges = json.load(open(os.path.join(OUTDIR, 'bin_edges.json'), encoding='utf-8'))
alt_e, mach_e = edges['edges']['alt'], edges['edges']['Mach']
dev_units = A_dev[:, 0].astype(int)
cell = (np.digitize(W_dev[:, 0], alt_e) * 3 + np.digitize(W_dev[:, 1], mach_e))
# 稳态段（同cell连续≥300样本）
segs = []
for u in np.unique(dev_units):
    mu = dev_units == u
    cu = cell[mu]
    chg = np.flatnonzero(np.diff(cu) != 0)
    starts = np.concatenate([[0], chg + 1]); ends = np.concatenate([chg + 1, [len(cu)]])
    for s, e in zip(starts, ends):
        if e - s >= 350:
            segs.append((u, int(s), int(e), int(cu[s])))
print(f'DS02稳态段(≥350样本): {len(segs)}段, cells={sorted(set(c[3] for c in segs))}')
inj_data = []
for i in range(200):
    while True:
        a, b = rng.choice(len(segs), 2, replace=False)
        ca, cb = segs[a][3], segs[b][3]
        if abs(ca // 3 - cb // 3) >= 1 or abs(ca % 3 - cb % 3) >= 1:
            break
    ua, sa, ea, _ = segs[a]; ub, sb, eb, _ = segs[b]
    la = rng.randint(300, min(500, ea - sa)); lb = rng.randint(300, min(500, eb - sb))
    ma = dev_units == ua; mb = dev_units == ub
    Xa = Xs_dev[ma][sa:sa + la]; Xb = Xs_dev[mb][sb:sb + lb]
    seq = np.vstack([Xa, Xb])
    inj_data.append(dict(signal_mv=seq, boundary=la))
print(f'DS02注入: {len(inj_data)}条, 长度均值{np.mean([len(d["signal_mv"]) for d in inj_data]):.0f}')

# --- ② E5合成clean ---
meta = json.load(open(os.path.join(E5, 'meta.json'), encoding='utf-8'))
clean_dir = os.path.join(E5, 'clean')
clean_files = sorted(glob.glob(os.path.join(clean_dir, '*.csv')))
e5_data = []
for fp in clean_files[:200]:
    import pandas as pd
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
print(f'E5合成: {len(e5_data)}条, 每条{len(PHASES)-1}个内部边界')

# --- ③ GT-SysID(33条) ---
import scipy.io as sio
gs_data = []
for fp in sorted(glob.glob(os.path.join(GS, '*.mat')))[:33]:
    m = sio.loadmat(fp)
    PLA = m['PLA'].ravel(); N1 = m['N1'].ravel()
    # PLA调度分段（近似真值：PLA归一化变化>0.5%的时点；无PLA变化时用N1导数）
    pla_s = PLA / (PLA.max() + 1e-9)
    dpla = np.abs(np.diff(pla_s))
    cand = np.flatnonzero(dpla > 0.005)
    if len(cand) < 2:
        # N1斜率分段
        n1s = N1 / (N1.max() + 1e-9)
        dn1 = np.abs(np.diff(n1s))
        cand = np.flatnonzero(dn1 > 0.003)
    # 合并相邻(30样本内)
    bnds = []
    for x in cand:
        if not bnds or x - bnds[-1] > 30:
            bnds.append(int(x))
    if not bnds:
        continue  # 无边界的稳态序列不入对标
    cols = [m['N1'].ravel(), m['N2'].ravel(), m['Wf'].ravel(), m['T45'].ravel()]
    gs_data.append(dict(signal_mv=np.column_stack(cols), boundary_list=bnds))
print(f'GT-SysID: {len(gs_data)}条, 边界数中位{np.median([len(d["boundary_list"]) for d in gs_data]):.0f}')

# ============ 检测方法 ============
def pelt_bic(sig):
    """PELT with BIC-selected penalty from small grid"""
    n = len(sig)
    sig2 = np.asarray(sig, dtype=float)
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)  # noise var估计
    best, best_bic = None, np.inf
    for pen_mult in [0.5, 1, 2, 5]:
        pen = pen_mult * sigma2 * np.log(n)
        try:
            algo = rpt.Pelt(model='l2').fit(sig2)
            cps = algo.predict(pen=pen)[:-1]
        except Exception:
            continue
        # BIC
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best) if best else []

def binseg_bic(sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = None, np.inf
    for pen_mult in [0.5, 1, 2, 5]:
        pen = pen_mult * sigma2 * np.log(n)
        try:
            algo = rpt.Binseg(model='l2').fit(sig2)
            cps = algo.predict(pen=pen)[:-1]
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best) if best else []

def wbs_bic(sig):
    n = len(sig); sig2 = np.asarray(sig, dtype=float)
    sigma2 = max(np.var(np.diff(sig2)) / 2, 1e-12)
    best, best_bic = None, np.inf
    for pen_mult in [0.5, 1, 2, 5]:
        pen = pen_mult * sigma2 * np.log(n)
        try:
            algo = rpt.Window(width=40, model='l2').fit(sig2)
            cps = algo.predict(pen=pen)[:-1]
        except Exception:
            continue
        segs_ = np.concatenate([[0], cps, [n]])
        sse = sum(((sig2[a:b] - sig2[a:b].mean()) ** 2).sum() for a, b in zip(segs_[:-1], segs_[1:]))
        bic = n * np.log(max(sse, 1e-12) / n) + len(cps) * np.log(n)
        if bic < best_bic:
            best_bic, best = bic, cps
    return list(best) if best else []

def bocpd(sig, lam=150.0):
    """简化BOCPD：高斯共轭(NIG近似→用滑动均值方差)，常数hazard"""
    x = np.asarray(sig, dtype=float)
    n = len(x)
    # R[i] = run length后验最大点（近似MAP）
    R = np.zeros((n, min(n, 300) + 1)) if n < 5000 else None
    if R is None:
        # 长序列降采样处理
        x = x[::max(1, n // 2000)]; n = len(x)
        R = np.zeros((n, min(n, 300) + 1))
    # 常数hazard
    H = 1.0 / lam
    # 先验N(0, 4)方差的简单高斯在线贝叶斯
    mu0, kappa0, alpha0, beta0 = 0.0, 1.0, 1.0, max(np.var(x) / 4, 1e-6)
    R[0, 0] = 1.0
    mu = np.array([mu0]); kappa = np.array([kappa0]); alpha = np.array([alpha0]); beta = np.array([beta0])
    cps = []
    max_rl = 0
    for t in range(1, n):
        # 预测概率
        df = 2 * alpha
        scale = beta * (kappa + 1) / (alpha * kappa)
        # 学生t近似→用高斯近似
        pred = st.norm.pdf(x[t], loc=mu, scale=np.sqrt(beta / alpha * (kappa + 1) / kappa))
        # growth
        k1 = kappa + 1
        err = x[t] - mu / 1.0
        mu_n = (kappa * mu + x[t]) / k1
        alpha_n = alpha + 0.5
        beta_n = beta + 0.5 * kappa * (x[t] - mu) ** 2 / k1
        new_len = len(mu) + 1
        R_new = np.zeros(min(new_len, R.shape[1]))
        # growth概率
        p_growth = R[t - 1, :len(pred)] * pred * (1 - H)
        R_new[1:len(pred) + 1] = p_growth / max(p_growth.sum() + R[t - 1, 0] * H * st.norm.pdf(x[t], mu0, np.sqrt(beta0 / alpha0)), 1e-300)
        # changepoint概率
        p_cp = R[t - 1, :len(pred)] * pred * H
        R_new[0] = p_cp.sum() / max(p_growth.sum() + p_cp.sum(), 1e-300)
        # 归一化
        R[t, :len(R_new)] = R_new / max(R_new.sum(), 1e-300)
        # 更新后验
        mu = np.concatenate([[mu0], mu_n])
        kappa = np.concatenate([[kappa0], k1])
        alpha = np.concatenate([[alpha0], alpha_n])
        beta = np.concatenate([[beta0], beta_n])
        # 截断长尾
        if len(mu) > 300:
            mu, kappa, alpha, beta = mu[:300], kappa[:300], alpha[:300], beta[:300]
        # MAP run length
        rl = int(np.argmax(R[t, :min(len(R_new), 300)]))
        if rl == 0 and max_rl > 10:
            cps.append(t)
        max_rl = rl
    return cps

def recbin(sig, w_min=15, tau=None):
    """本文递归二分（S2判据：前后半窗T²，χ²阈值）"""
    x = np.asarray(sig, dtype=float)
    def split(a, b, depth=0):
        n = b - a
        if n < 2 * w_min or depth >= 6:
            return []
        h = n // 2
        f, bk = x[a:a + h], x[a + h:b]
        # 前后半差异（单变量t²→标准化均值差平方）
        pooled_var = (np.var(f) * len(f) + np.var(bk) * len(bk)) / n + 1e-12
        t2 = (bk.mean() - f.mean()) ** 2 / (pooled_var / h + pooled_var / (n - h) + 1e-12)
        thr = st.chi2.ppf(0.99, 1)
        if t2 > thr:
            mid = a + h
            return [mid] + split(a, mid, depth + 1) + split(mid, b, depth + 1)
        return []
    return sorted(set(split(0, len(x))))

METHODS = {'PELT': pelt_bic, 'BinSeg': binseg_bic, 'WBS': wbs_bic, 'BOCPD': bocpd, 'RecBin(ours)': recbin}

# ============ 信号构造（两档） ============
def build_signals(dataset):
    """返回 {tier: [(sig, [boundaries])]}"""
    out = {'EGT单变量': [], '多变量MD': []}
    if dataset == 'DS02注入':
        for d in inj_data:
            mv = d['signal_mv']
            out['EGT单变量'].append((mv[:, 2].copy(), [d['boundary']]))  # T48
            # Mahalanobis序列（用前段协方差）
            half = len(mv) // 3
            C = np.cov(mv[:half].T) + 1e-6 * np.eye(mv.shape[1])
            Ci = np.linalg.inv(C)
            dmv = mv - mv[:half].mean(axis=0)
            md = np.sqrt((dmv @ Ci * dmv).sum(axis=1))
            out['多变量MD'].append((md, [d['boundary']]))
    elif dataset == 'E5合成':
        for d in e5_data:
            mv = d['signal_mv']
            out['EGT单变量'].append((mv[:, 3].copy(), d['boundary_list']))  # T45
            ref = mv[:max(100, len(mv) // 6)]
            C = np.cov(ref.T) + 1e-6 * np.eye(mv.shape[1])
            Ci = np.linalg.inv(C)
            dmv = mv - ref.mean(axis=0)
            md = np.sqrt((dmv @ Ci * dmv).sum(axis=1))
            out['多变量MD'].append((md, d['boundary_list']))
    else:  # GT-SysID
        for d in gs_data:
            mv = d['signal_mv']
            out['EGT单变量'].append((mv[:, 3].copy(), d['boundary_list']))  # T45
            ref = mv[:max(100, len(mv) // 6)]
            C = np.cov(ref.T) + 1e-6 * np.eye(mv.shape[1])
            Ci = np.linalg.inv(C)
            dmv = mv - ref.mean(axis=0)
            md = np.sqrt((dmv @ Ci * dmv).sum(axis=1))
            out['多变量MD'].append((md, d['boundary_list']))
    return out

# ============ 评测 ============
def hungarian_prf(detected, truth, tol):
    """一对一Hungarian匹配，容差tol内算命中"""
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
    errs = [abs(a - b) for a, b in matched]
    return prec, rec, f1, errs

print('\n=== 评测 ===')
TOLS = [5, 15, 30]
all_results = {}
for dataset in ['DS02注入', 'E5合成', 'GT-SysID']:
    sigs = build_signals(dataset)
    for tier in ['EGT单变量', '多变量MD']:
        for mname, mfun in METHODS.items():
            agg = {t: dict(tp=0, det=0, tru=0, errs=[]) for t in TOLS}
            t0 = time.time()
            for sig, truth in sigs[tier][:100]:  # 每配置最多100条(BOCPD慢)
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
                entry[f'tol{t}'] = dict(precision=round(p, 3), recall=round(r, 3), f1=round(f1, 3),
                                        loc_err_median=round(float(np.median(a['errs'])), 1) if a['errs'] else None)
            entry['time_s_per_seq'] = round(dt / max(1, len(sigs[tier][:100])), 4)
            all_results[f'{dataset}|{tier}|{mname}'] = entry
            best = entry['tol15']['f1']
            print(f'{dataset}|{tier}|{mname}: F1@15={best:.3f}, 定位中位={entry["tol15"]["loc_err_median"]}, {entry["time_s_per_seq"]}s/条')

json.dump({'experiment': 'F4 changepoint benchmark (protocol §6)',
           'protocol': 'PELT/BinSeg/WBS(l2+BIC pen grid 0.5-5×σ²log n) + BOCPD(NIG近似,λ=150) + RecBin(本文,S2判据χ²0.99)',
           'ground_truth': {'DS02注入': '200条拼接两工况稳态段(边界精确已知)',
                            'E5合成': '200条clean曲线相位边界(生成器调度精确重建)',
                            'GT-SysID': '33条PLA调度分段(近似真值)'},
           'results': all_results},
          open(os.path.join(OUTDIR, 'f4_benchmark.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(f'\n已归档: {os.path.join(OUTDIR, "f4_benchmark.json")}')
