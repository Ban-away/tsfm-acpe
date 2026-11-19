# -*- coding: utf-8 -*-
"""
F6 混合判据验证 + F0-b 条件点支撑度（DS02侧）
按《补充实验F0-F5详细协议v2》§5.6与§2实现：
- 真值：J_w>=1（alt×Mach 3×3训练分位口径，与F1/F2a一致）
- 判据：S1条件漂移 / S2前后半窗T²(岭正则) / S3 EGT斜率（T48）；S4需模型前向（无checkpoint，不评估，如实声明）
- τ1/τ3：训练机组纯窗上5%误触发分位（先验）；S2阈值=χ²(0.99, d)
- 指标：召回(J=1/2/≥3分档)、误触发、精确率F1、κ、拆分有效性(递归拆到W_min=15子窗J=0占比)、判据两两Jaccard
- 原理性漏检：J>=1且d_w小的窗口显式计数
F0-b：d_M(Mahalanobis,岭1e-6)+kNN，按P/B/M分层，P vs M效应量(Cliff's δ)
"""
import json, os, sys, glob
import numpy as np
from scipy import stats as st
from scipy.spatial.distance import cdist

sys.stdout.reconfigure(encoding='utf-8')

H5 = r"D:\Development\paper\data\01_燃机与涡扇仿真\N-CMAPSS\data_set\N-CMAPSS_DS02-006.h5"
OUTDIR = r"D:\weixw\Documents\WorkBuddy\2026-11-11-17-18-29\outputs"
W_LEN = 60
TRAIN_UNITS = [2, 5, 10, 16, 18]
TEST_UNITS = [11, 14, 15, 20]
COND_NAMES = ['alt', 'Mach', 'TRA', 'T2']
EGT_IDX = 2  # T48

import h5py
print('加载数据...')
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
    T48_dev = f['X_s_dev'][:, EGT_IDX]; T48_test = f['X_s_test'][:, EGT_IDX]
    wname = [x.decode() for x in f['W_var'][:]]
assert wname == COND_NAMES, wname

W_all = np.vstack([W_dev, W_test])
unit_all = np.concatenate([A_dev[:, 0].astype(int), A_test[:, 0].astype(int)])
T48_all = np.concatenate([T48_dev, T48_test])

# 训练分位边界（冻结自bin_edges.json）
edges = json.load(open(os.path.join(OUTDIR, 'bin_edges.json'), encoding='utf-8'))
alt_e = edges['edges']['alt']; mach_e = edges['edges']['Mach']
assert edges['edge_source'] == 'train', '须用训练分位口径'
print(f'边界(train分位): alt={alt_e}, Mach={mach_e}')

# 训练统计（条件列σ、标准化）
train_rows = np.isin(unit_all, TRAIN_UNITS)
sigma_k = W_all[train_rows].std(axis=0)  # (4,)
mu_k = W_all[train_rows].mean(axis=0)

def stratify_unit(u):
    """返回该机组的 J_w, m_w(最短段长), S1/S2/S3统计, d_w, 窗数"""
    m = unit_all == u
    Wu = W_all[m]; Tu = T48_all[m]
    n_win = len(Tu) // W_LEN
    Wu = Wu[:n_win * W_LEN].reshape(n_win, W_LEN, 4)
    Tu = Tu[:n_win * W_LEN].reshape(n_win, W_LEN)
    # 工况格编码与J_w
    code = np.digitize(Wu[:, :, 0], alt_e).astype(np.int64) * 3 + np.digitize(Wu[:, :, 1], mach_e)
    J = (np.diff(code, axis=1) != 0).sum(axis=1)
    # m_w: 最短连续同码段长
    mw = np.zeros(n_win, dtype=int)
    for i in range(n_win):
        c = code[i]
        chg = np.flatnonzero(np.diff(c) != 0)
        seg = np.diff(np.concatenate([[-1], chg, [len(c) - 1]]))
        mw[i] = seg.min()
    # S1: |c_k(t+W/2) - c_k(t)| / sigma_k, max over k
    s1 = (np.abs(Wu[:, W_LEN // 2, :] - Wu[:, 0, :]) / sigma_k).max(axis=1)
    # S2: 前后半窗T²（岭正则）
    fh = Wu[:, :W_LEN // 2, :]; bh = Wu[:, W_LEN // 2:, :]
    d = 4
    s2 = np.zeros(n_win)
    mu_f = fh.mean(axis=1); mu_b = bh.mean(axis=1)
    # 批量协方差（每窗独立太贵→用合并近似？协议要求逐窗T²。逐窗4维30样本可行）
    for i in range(n_win):
        Sf = np.cov(fh[i].T); Sb = np.cov(bh[i].T)
        Sp = (Sf + Sb) / 2
        lam = 1e-3 * np.trace(Sp) / d
        Sp = Sp + lam * np.eye(d)
        diff = mu_b[i] - mu_f[i]
        s2[i] = diff @ np.linalg.solve(Sp, diff)
    # S3: T48斜率（线性回归，每窗）
    tvec = np.arange(W_LEN, dtype=float)
    tc = tvec - tvec.mean()
    denom = (tc ** 2).sum()
    Tu_c = Tu - Tu.mean(axis=1, keepdims=True)
    s3 = np.abs((Tu_c * tc).sum(axis=1) / denom)  # |斜率| K/sample
    # d_w: max_k |mean(后半)-mean(前半)|/sigma_k
    dw = (np.abs(mu_b - mu_f) / sigma_k).max(axis=1)
    # 条件向量（窗内均值，标准化）
    cw = (Wu.mean(axis=1) - mu_k) / sigma_k
    return dict(J=J, m=mw, s1=s1, s2=s2, s3=s3, dw=dw, cw=cw, n_win=n_win, code=code)

print('分层与判据统计（训练机组标定τ + 测试机组评估）...')
tr_stats = {u: stratify_unit(u) for u in TRAIN_UNITS}
te_stats = {u: stratify_unit(u) for u in TEST_UNITS}

# === τ标定（训练机组纯窗，5%误触发） ===
tr_s1_pure = np.concatenate([s['s1'][s['J'] == 0] for s in tr_stats.values()])
tr_s3_pure = np.concatenate([s['s3'][s['J'] == 0] for s in tr_stats.values()])
tau1 = float(np.percentile(tr_s1_pure, 95))
tau3 = float(np.percentile(tr_s3_pure, 95))
tau2 = float(st.chi2.ppf(0.99, 4))
print(f'τ1={tau1:.4f}, τ3={tau3:.4f} (训练纯窗95分位), τ2=χ²(0.99,4)={tau2:.3f}')

# === 评估（测试机组） ===
J_all, s1_all, s2_all, s3_all, dw_all, m_all, u_all, code_all = [], [], [], [], [], [], [], []
for u in TEST_UNITS:
    s = te_stats[u]
    J_all.append(s['J']); s1_all.append(s['s1']); s2_all.append(s['s2']); s3_all.append(s['s3'])
    dw_all.append(s['dw']); m_all.append(s['m']); u_all.append(np.full(s['n_win'], u))
    code_all.append(s['code'])
J = np.concatenate(J_all); S1 = np.concatenate(s1_all); S2 = np.concatenate(s2_all)
S3 = np.concatenate(s3_all); DW = np.concatenate(dw_all); MM = np.concatenate(m_all)
UU = np.concatenate(u_all); CODE = np.concatenate(code_all)
n = len(J)
mixed = J >= 1
pure = ~mixed
print(f'测试窗共{n}, 混合{mixed.sum()} ({mixed.mean():.1%}), 纯{pure.sum()}')

T1 = S1 > tau1
T2 = S2 > tau2
T3 = S3 > tau3
COMBO = T1 | T3 | T2  # S1∨S3∨S2（S4无checkpoint不评估，协议组合的模型无关部分）

def report(name, trig):
    rec = trig[mixed].mean() if mixed.any() else float('nan')
    ft = trig[pure].mean() if pure.any() else float('nan')
    prec = trig[mixed].sum() / trig.sum() if trig.sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    # κ（二值一致）
    jb = st.chi2_contingency(np.array([[ (pure & ~trig).sum(), (pure & trig).sum()],
                                        [(mixed & ~trig).sum(), (mixed & trig).sum()]]))
    # Cohen's kappa手算
    po = ((pure & ~trig).sum() + (mixed & trig).sum()) / n
    pp = pure.mean(); pe_tr = trig.mean()
    pe = pp * (1 - pe_tr) + (1 - pp) * pe_tr
    kappa = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    # 按J分档召回
    rJ = {}
    for lo, hi, lab in [(1, 1, 'J=1'), (2, 2, 'J=2'), (3, 99, 'J>=3')]:
        mm = (J >= lo) & (J <= hi)
        rJ[lab] = float(trig[mm].mean()) if mm.any() else float('nan')
    print(f'{name}: 召回={rec:.3f} {rJ}, 误触发={ft:.3f}, P={prec:.3f}, F1={f1:.3f}, κ={kappa:.3f}')
    return dict(recall=float(rec), recall_by_J=rJ, false_trigger=float(ft),
                precision=float(prec), f1=float(f1), kappa=float(kappa),
                n_triggered=int(trig.sum()))

res = {}
res['S1_drift'] = report('S1', T1)
res['S2_t2'] = report('S2', T2)
res['S3_egt_slope'] = report('S3', T3)
res['COMBO_S1vS3vS2'] = report('COMBO', COMBO)

# === 拆分有效性（COMBO触发的窗递归拆到W_min=15） ===
def split_validity():
    """触发窗按中点递归二分(W60→30→15)，统计子窗J=0占比"""
    trig_idx = np.flatnonzero(COMBO)
    sub_total, sub_pure = 0, 0
    for i in trig_idx:
        u = UU[i]; s = te_stats[u]
        wi = i - (np.cumsum([te_stats[x]['n_win'] for x in TEST_UNITS])[TEST_UNITS.index(u)] - te_stats[u]['n_win'])
        c = s['code'][wi]  # (60,) 工况码序列
        # 递归拆：判定子窗是否"仍触发"用条件码首末差（S1的离散版，避免重算T²）
        def rec_split(cc, depth=0):
            if len(cc) <= 15 or depth >= 2:
                return [cc]
            # 触发检查：码变化
            if np.all(cc == cc[0]):
                return [cc]
            mid = len(cc) // 2
            return rec_split(cc[:mid], depth + 1) + rec_split(cc[mid:], depth + 1)
        subs = rec_split(c)
        for sc_ in subs:
            sub_total += 1
            if np.all(sc_ == sc_[0]):
                sub_pure += 1
    return sub_pure / sub_total if sub_total else float('nan'), sub_total

sv, n_sub = split_validity()
print(f'拆分有效性: {sv:.3f}（{n_sub}个子窗，递归到W=15）')
res['split_validity'] = dict(frac_pure_subwindows=float(sv), n_subwindows=int(n_sub))

# === 原理性漏检：J>=1但d_w小 ===
miss = mixed & ~COMBO
dw_bins = [0.05, 0.1, 0.2, 0.5, 1.0]
miss_by_dw = {f'dw<{b}': int((miss & (DW < b)).sum()) for b in dw_bins}
print(f'漏检{miss.sum()}个混合窗, 按d_w: {miss_by_dw}')
res['principled_miss'] = dict(n_miss=int(miss.sum()), miss_by_dw=miss_by_dw,
                              note='J>=1且判据未触发；d_w小=两工况格相邻数值不可见，构成原理性上限')

# === 判据两两Jaccard ===
jac = {}
for a, b in [('S1', 'S2'), ('S1', 'S3'), ('S2', 'S3')]:
    ta = {'S1': T1, 'S2': T2, 'S3': T3}[a]; tb = {'S1': T1, 'S2': T2, 'S3': T3}[b]
    jac[f'{a}-{b}'] = float((ta & tb).sum() / (ta | tb).sum()) if (ta | tb).sum() else float('nan')
print(f'Jaccard: {jac}')
res['pairwise_jaccard'] = jac

# === F0-b 条件点支撑度 ===
print('\n=== F0-b 支撑度 ===')
# 训练窗条件向量（标准化后）
tr_cw = np.concatenate([s['cw'] for s in tr_stats.values()])
mu_tr = tr_cw.mean(axis=0)
cov_tr = np.cov(tr_cw.T) + 1e-6 * np.eye(4)
cov_inv = np.linalg.inv(cov_tr)
te_cw = np.concatenate([s['cw'] for s in te_stats.values()])
dm = np.sqrt(((te_cw - mu_tr) @ cov_inv * (te_cw - mu_tr)).sum(axis=1))
# kNN（到训练条件向量的最近邻欧氏距离，子采样加速）
rng = np.random.RandomState(42)
sub = tr_cw[rng.choice(len(tr_cw), min(60000, len(tr_cw)), replace=False)]
dmat = cdist(te_cw[:5000], sub)  # 前5000窗算kNN（内存可控）
knn = dmat.min(axis=1)
knn_full = np.full(n, np.nan); knn_full[:5000] = knn

# 分层P/B/M
strat = np.where(J == 0, 'P', np.where((J >= 1) & (MM <= 5), 'B', 'M'))
f0b = {}
for layer in ['P', 'B', 'M']:
    msk = strat == layer
    if msk.sum() == 0:
        continue
    f0b[layer] = dict(n=int(msk.sum()),
                      dM_mean=float(dm[msk].mean()), dM_median=float(np.median(dm[msk])),
                      dM_p90=float(np.percentile(dm[msk], 90)))
    km = ~np.isnan(knn_full[msk])
    if km.sum():
        f0b[layer]['kNN_median'] = float(np.median(knn_full[msk][km]))
    print(f'{layer}: n={msk.sum()}, dM均值={dm[msk].mean():.3f} 中位={np.median(dm[msk]):.3f} P90={np.percentile(dm[msk],90):.3f}')
# Cliff's delta P vs M
def cliffs_delta(x, y):
    xv, yv = np.asarray(x), np.asarray(y)
    gt = (xv[:, None] > yv[None, :]).sum()
    lt = (xv[:, None] < yv[None, :]).sum()
    return float((gt - lt) / (len(xv) * len(yv)))
dP = dm[strat == 'P']; dM_m = dm[strat == 'M']
cd = cliffs_delta(dM_m, dP)
print(f"Cliff's δ(M vs P) = {cd:.3f}（正=M层更远=外推假设成立）")
f0b['effect'] = dict(cliffs_delta_M_vs_P=cd,
                     interpretation='正值支持"混合窗条件点落在训练分布外"；负值/≈0则外推不是机制')
f0b['note'] = 'd_M=窗均值条件向量(标准化)到训练分布的马氏距离(岭1e-6)；kNN取前5000窗对60000训练子样本'

# === 归档 ===
result = {
    'experiment': 'F6 criterion validation + F0-b support degree (DS02)',
    'protocol': '补充实验F0-F5详细协议v2 §5.6/§2；训练分位边界(bin_edges.json冻结)',
    'F0a': 'FiLM条件=窗内均值(4维)，代码行119 Wm[t-W+1:t+1].mean(0)——闸门通过',
    'thresholds': dict(tau1=tau1, tau2=tau2, tau3=tau3,
                       calibration='训练机组纯窗95分位(S1/S3)；χ²(0.99,4)(S2)'),
    'F6': res,
    'F6_limitation': 'S4需模型前向且无checkpoint归档——不评估（协议允许：confirmatory only）；组合判据为S1∨S3∨S2（协议组合的模型无关部分）',
    'F0b': f0b,
    'data': dict(test_windows=int(n), mixed=int(mixed.sum()), pure=int(pure.sum()),
                 units_test=TEST_UNITS, units_train=TRAIN_UNITS),
}
fp = os.path.join(OUTDIR, 'f3b_criterion_eval.json')
json.dump(result, open(fp, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
fp2 = os.path.join(OUTDIR, 'f0b_support.json')
json.dump({k: result[k] for k in ['experiment', 'protocol', 'F0b']}, open(fp2, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print(f'\n已归档: {fp}\n已归档: {fp2}')

# 预设结局判定
rec_combo = res['COMBO_S1vS3vS2']['recall']
if rec_combo >= 0.80 and sv >= 0.85:
    verdict = '判据可用，F3-c按原设计执行'
elif rec_combo >= 0.50:
    verdict = 'F3-c仅探索性（召回0.50-0.80）'
else:
    verdict = '判据不可用→F3-c取消，结论改写为"窗口级混合在DS02上数值不可判"'
print(f'\n预设结局判定: 召回={rec_combo:.3f}, 拆分有效性={sv:.3f} → {verdict}')
