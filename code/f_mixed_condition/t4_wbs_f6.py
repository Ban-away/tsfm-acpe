# -*- coding: utf-8 -*-
"""
T4: WBS替换F6的S2判据后端, 重评在线工况识别 (文档2 §4-T4)
设计:
  - 真值/口径与F6完全一致: J_w>=1(alt×Mach 3×3训练分位), W=60, 测试机组[11,14,15,20]
  - 三个后端并报, 全部标定到"训练纯窗5%误触发"先验:
      S2_orig  前后半窗T²(χ²(0.99,4)——原F6口径)
      WBS      ruptures Window(l2)惩罚乘子λ扫到5%FT
      CUSUM    滑动均值差(尺度因子扫到5%FT)——宽松容差上界参考
  - COMBO' = S1 ∨ S3 ∨ 后端 (S1/S3沿用F6的τ)
预注册判定(文档2): 召回≥0.50且κ≥0.30→在线识别可保留; 否则写"受d_w<0.05数值不可见切换限制"
"""
import json, os, sys
import numpy as np
from scipy import stats as st
import ruptures as rpt
sys.stdout.reconfigure(encoding='utf-8')

H5 = '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5'
EDGES = '/root/autodl-tmp/logs_results/bin_edges.json'
W_LEN = 60
TRAIN_UNITS = [2, 5, 10, 16, 18]
TEST_UNITS = [11, 14, 15, 20]

import h5py
print('加载数据...')
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
    T48_dev = f['X_s_dev'][:, 2]; T48_test = f['X_s_test'][:, 2]
W_all = np.vstack([W_dev, W_test])
unit_all = np.concatenate([A_dev[:, 0].astype(int), A_test[:, 0].astype(int)])
T48_all = np.concatenate([T48_dev, T48_test])

ej = json.load(open(EDGES, encoding='utf-8'))
alt_e, mach_e = ej['edges']['alt'], ej['edges']['Mach']

train_rows = np.isin(unit_all, TRAIN_UNITS)
sigma_k = W_all[train_rows].std(axis=0)
mu_k = W_all[train_rows].mean(axis=0)

def unit_windows(u):
    m = unit_all == u
    Wu = W_all[m]; Tu = T48_all[m]
    n_win = len(Tu) // W_LEN
    Wu = Wu[:n_win * W_LEN].reshape(n_win, W_LEN, 4)
    Tu = Tu[:n_win * W_LEN].reshape(n_win, W_LEN)
    code = (np.digitize(Wu[:, :, 0], alt_e).astype(np.int64) * 3
            + np.digitize(Wu[:, :, 1], mach_e))
    J = (np.diff(code, axis=1) != 0).sum(axis=1)
    s1 = (np.abs(Wu[:, W_LEN // 2, :] - Wu[:, 0, :]) / sigma_k).max(axis=1)
    fh = Wu[:, :W_LEN // 2, :]; bh = Wu[:, W_LEN // 2:, :]
    mu_f = fh.mean(axis=1); mu_b = bh.mean(axis=1)
    d = 4
    s2 = np.zeros(n_win)
    for i in range(n_win):
        Sf = np.cov(fh[i].T); Sb = np.cov(bh[i].T)
        Sp = (Sf + Sb) / 2
        lam = 1e-3 * np.trace(Sp) / d
        Sp = Sp + lam * np.eye(d)
        diff = mu_b[i] - mu_f[i]
        s2[i] = diff @ np.linalg.solve(Sp, diff)
    tvec = np.arange(W_LEN, dtype=float); tc = tvec - tvec.mean()
    Tu_c = Tu - Tu.mean(axis=1, keepdims=True)
    s3 = np.abs((Tu_c * tc).sum(axis=1) / (tc ** 2).sum())
    dw = (np.abs(mu_b - mu_f) / sigma_k).max(axis=1)
    return dict(J=J, s1=s1, s2=s2, s3=s3, dw=dw, Wu=Wu, n_win=n_win)

print('分层统计...')
tr_stats = {u: unit_windows(u) for u in TRAIN_UNITS}
te_stats = {u: unit_windows(u) for u in TEST_UNITS}

# τ标定 (S1/S3: 训练纯窗95分位; 与F6一致)
tr_s1_pure = np.concatenate([s['s1'][s['J'] == 0] for s in tr_stats.values()])
tr_s3_pure = np.concatenate([s['s3'][s['J'] == 0] for s in tr_stats.values()])
tau1 = float(np.percentile(tr_s1_pure, 95))
tau3 = float(np.percentile(tr_s3_pure, 95))
tau2 = float(st.chi2.ppf(0.99, 4))
print(f'τ1={tau1:.4f}, τ3={tau3:.4f}, τ2=χ²(0.99,4)={tau2:.3f}')

# 测试集汇总
J = np.concatenate([te_stats[u]['J'] for u in TEST_UNITS])
S1 = np.concatenate([te_stats[u]['s1'] for u in TEST_UNITS])
S2v = np.concatenate([te_stats[u]['s2'] for u in TEST_UNITS])
S3 = np.concatenate([te_stats[u]['s3'] for u in TEST_UNITS])
DW = np.concatenate([te_stats[u]['dw'] for u in TEST_UNITS])
Wstack = np.concatenate([te_stats[u]['Wu'] for u in TEST_UNITS], axis=0)
n = len(J); mixed = J >= 1; pure = ~mixed
print(f'测试窗{n}, 混合{mixed.sum()} ({mixed.mean():.1%})')

T1f = S1 > tau1
T3f = S3 > tau3

# ===== WBS后端 =====
def wbs_detect(w, lam):
    """w: (60,4)条件序列; 返回检出变点数。惩罚=lam*sigma2*log(n)"""
    nn = len(w)
    sigma2 = max(np.var(np.diff(w, axis=0)) / 2, 1e-12)
    pen = lam * sigma2 * np.log(nn)
    try:
        cps = rpt.Window(width=15, model='l2', min_size=10).fit(w).predict(pen=pen)[:-1]
    except Exception:
        cps = []
    return len(cps)

# 训练纯窗子采样标定λ (目标5% FT)
rng = np.random.RandomState(42)
tr_pure_W = []
for u in TRAIN_UNITS:
    s = tr_stats[u]
    idx = np.flatnonzero(s['J'] == 0)
    if len(idx) > 6000:
        idx = rng.choice(idx, 6000, replace=False)
    tr_pure_W.append(s['Wu'][idx])
tr_pure_W = np.concatenate(tr_pure_W, axis=0)
print(f'标定窗(训练纯, 子采样): {len(tr_pure_W)}')

best_lam = None
for lam in [5, 10, 20, 50, 100, 200, 500, 1000]:
    ft = np.mean([wbs_detect(tr_pure_W[i], lam) > 0 for i in range(0, len(tr_pure_W), 4)])
    print(f'  λ={lam}: FT={ft:.3%}')
    if ft <= 0.055 and best_lam is None:
        best_lam = lam
if best_lam is None:
    best_lam = 1000
print(f'选定λ={best_lam}')

wbs_trig = np.array([wbs_detect(Wstack[i], best_lam) > 0 for i in range(n)])

# ===== CUSUM后端(滑动均值差, 尺度因子标定) =====
def cusum_trig(w, k_scale):
    """w:(60,4); 滑动窗均值差超k_scale*sigma/sqrt(w)即触发"""
    nn = len(w); wq = max(10, nn // 6)
    sig = w.std(axis=0) + 1e-12
    thr = k_scale * sig / np.sqrt(wq)
    for i in range(wq, nn - wq):
        if (np.abs(w[i:i + wq].mean(axis=0) - w[i - wq:i].mean(axis=0)) > thr).any():
            return True
    return False

best_k = None
for k_scale in [3, 4, 5, 6, 8, 10, 15]:
    ft = np.mean([cusum_trig(tr_pure_W[i], k_scale) for i in range(0, len(tr_pure_W), 8)])
    print(f'  CUSUM k={k_scale}: FT={ft:.3%}')
    if ft <= 0.055 and best_k is None:
        best_k = k_scale
if best_k is None:
    best_k = 15
print(f'选定k={best_k}')
cus_trig = np.array([cusum_trig(Wstack[i], best_k) for i in range(n)])

# ===== 报告 =====
def report(name, trig):
    rec = trig[mixed].mean()
    ft = trig[pure].mean()
    prec = trig[mixed].sum() / trig.sum() if trig.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    po = ((pure & ~trig).sum() + (mixed & trig).sum()) / n
    pe = pure.mean() * (1 - trig.mean()) + (1 - pure.mean()) * trig.mean()
    kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    rJ = {}
    for lo, hi, lab in [(1, 1, 'J=1'), (2, 2, 'J=2'), (3, 99, 'J>=3')]:
        mm = (J >= lo) & (J <= hi)
        rJ[lab] = float(trig[mm].mean()) if mm.any() else float('nan')
    print(f'{name}: 召回={rec:.3f} {rJ}, FT={ft:.3f}, P={prec:.3f}, F1={f1:.3f}, κ={kappa:.3f}')
    return dict(recall=float(rec), recall_by_J=rJ, false_trigger=float(ft),
                precision=float(prec), f1=float(f1), kappa=float(kappa),
                n_triggered=int(trig.sum()))

res = {}
T2f = S2v > tau2
print('\n=== 后端standalone(5%FT标定) ===')
res['S2_orig_T2'] = report('S2_orig(χ²0.99)', T2f)
res['WBS_backend'] = report(f'WBS(λ={best_lam})', wbs_trig)
res['CUSUM_backend'] = report(f'CUSUM(k={best_k})', cus_trig)

print('\n=== COMBO(S1∨S3∨后端) ===')
res['COMBO_S1vS3vS2_orig'] = report('COMBO_orig', T1f | T3f | T2f)
res['COMBO_S1vS3vWBS'] = report('COMBO_WBS', T1f | T3f | wbs_trig)
res['COMBO_S1vS3vCUSUM'] = report('COMBO_CUSUM', T1f | T3f | cus_trig)

# 原理性漏检(以最佳COMBO为准)
best_combo = T1f | T3f | wbs_trig
miss = mixed & ~best_combo
miss_by_dw = {f'dw<{b}': int((miss & (DW < b)).sum()) for b in [0.05, 0.1, 0.2, 0.5, 1.0]}
print(f'\n最佳COMBO(WBS)漏检{miss.sum()}, 按d_w: {miss_by_dw}')
res['principled_miss_WBS_combo'] = dict(n_miss=int(miss.sum()), miss_by_dw=miss_by_dw)

# 预注册判定
wbs_res = res['COMBO_S1vS3vWBS']
verdict = ('保留: 召回≥0.50且κ≥0.30' if wbs_res['recall'] >= 0.5 and wbs_res['kappa'] >= 0.3
           else f"不达标(召回{wbs_res['recall']:.3f}/κ{wbs_res['kappa']:.3f})→论文明写在线模式受d_w<0.05数值不可见切换限制")
res['pre_registered_verdict'] = verdict
print('预注册判定: ' + verdict)

json.dump({'experiment': 'T4: WBS/CUSUM后端替换F6的S2重评在线工况识别',
           'calibration': '训练纯窗5%FT先验(与F6的τ口径一致); WBS惩罚λ扫描/CUSUM尺度k扫描',
           'note': 'F6原COMBO召回0.136为基线; 64.5%漏检为d_w<0.05不可见切换(WBS亦不可检, 预期上限受限)',
           'results': res},
          open('/root/autodl-tmp/logs_results/t4_wbs_f6.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)
print('已存: t4_wbs_f6.json')
