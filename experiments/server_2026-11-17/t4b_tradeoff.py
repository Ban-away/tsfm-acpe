# -*- coding: utf-8 -*-
"""T4b: WBS后端在测试集的完整λ扫描(recall-FT权衡曲线) — 使负结论可量化"""
import json, os, sys
import numpy as np
from scipy import stats as st
import ruptures as rpt
sys.stdout.reconfigure(encoding='utf-8')

H5 = '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5'
EDGES = '/root/autodl-tmp/logs_results/bin_edges.json'
W_LEN = 60
TEST_UNITS = [11, 14, 15, 20]

import h5py
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
# 与F6/t4一致: W_all口径(测试机组全部行)
W_all = np.vstack([W_dev, W_test])
unit_all = np.concatenate([A_dev[:, 0].astype(int), A_test[:, 0].astype(int)])
ej = json.load(open(EDGES, encoding='utf-8'))
alt_e, mach_e = ej['edges']['alt'], ej['edges']['Mach']

J_list, W_list = [], []
for u in TEST_UNITS:
    m = unit_all == u
    Wu = W_all[m]
    n_win = len(Wu) // W_LEN
    Wu = Wu[:n_win * W_LEN].reshape(n_win, W_LEN, 4)
    code = (np.digitize(Wu[:, :, 0], alt_e).astype(np.int64) * 3
            + np.digitize(Wu[:, :, 1], mach_e))
    J_list.append((np.diff(code, axis=1) != 0).sum(axis=1))
    W_list.append(Wu)
J = np.concatenate(J_list); Wstack = np.concatenate(W_list, axis=0)
mixed = J >= 1; pure = ~mixed
n = len(J)
print(f'测试窗{n}, 混合{mixed.sum()}')

def wbs_detect(w, lam):
    nn = len(w)
    sigma2 = max(np.var(np.diff(w, axis=0)) / 2, 1e-12)
    pen = lam * sigma2 * np.log(nn)
    try:
        cps = rpt.Window(width=15, model='l2', min_size=10).fit(w).predict(pen=pen)[:-1]
    except Exception:
        cps = []
    return len(cps)

tradeoff = []
for lam in [1000, 2000, 5000, 10000, 30000, 100000, 300000]:
    trig = np.array([wbs_detect(Wstack[i], lam) > 0 for i in range(n)])
    rec = float(trig[mixed].mean()); ft = float(trig[pure].mean())
    prec = trig[mixed].sum() / trig.sum() if trig.sum() else 0.0
    po = ((pure & ~trig).sum() + (mixed & trig).sum()) / n
    pe = pure.mean() * (1 - trig.mean()) + (1 - pure.mean()) * trig.mean()
    kap = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    tradeoff.append(dict(lam=lam, recall=round(rec, 4), false_trigger=round(ft, 4),
                         precision=round(float(prec), 4), kappa=round(float(kap), 3)))
    print(f'λ={lam}: recall={rec:.3f}, FT={ft:.3f}, κ={kap:.3f}')

json.dump({'experiment': 'T4b: WBS后端测试集λ扫描(recall-FT权衡)',
           'reference': '原COMBO: recall=0.136/FT=0.218/κ=-0.031; WBS λ=1000: 0.855/0.596/0.039',
           'tradeoff': tradeoff},
          open('/root/autodl-tmp/logs_results/t4b_wbs_tradeoff.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False)
print('已存: t4b_wbs_tradeoff.json')
