# -*- coding: utf-8 -*-
"""验证0补充核验: D_film s42逐机组原始分布(均值/中位数/θ/计数), 排除分数尺度伪影"""
import numpy as np, json, h5py, sys, os
sys.stdout.reconfigure(encoding='utf-8')
NPZ = '/root/autodl-tmp/logs_results/E3_工况处理四臂/raw_scores_D_film_seed42.npz'
EDGES = '/root/autodl-tmp/logs_results/bin_edges.json'
H5 = '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5'
WIN = 60
with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
W_all = np.vstack([W_dev, W_test]); unit = np.vstack([A_dev, A_test])[:, 0].astype(int)
ej = json.load(open(EDGES, encoding='utf-8'))
edges = [np.array(ej['edges']['alt']), np.array(ej['edges']['Mach'])]

d = np.load(NPZ, allow_pickle=True)
print(f"{'机组':<5}{'层':<14}{'n':>6}{'均值':>10}{'中位':>10}{'P90':>10}{'θ':>10}")
for u in sorted(int(k.split('_')[1]) for k in d.files if k.startswith('scores_')):
    sc = d[f'scores_{u}'].astype(float); lb = d[f'labels_{u}'].astype(int)
    n_win = len(sc)
    w = W_all[unit == u][:n_win * WIN].reshape(n_win, WIN, W_all.shape[1])
    code = np.zeros((n_win, WIN), dtype=int)
    for i, c in enumerate((0, 1)):
        code = code * 3 + np.digitize(w[:, :, c], edges[i])
    J = (np.diff(code, axis=1) != 0).sum(axis=1)
    pure = J == 0; mixed = ~pure; neg = lb == 0; pos = lb == 1
    theta = np.percentile(sc[pure & neg], 99)
    print(f"u{u:<4}θ={theta:>10.3f}")
    for name, m in [('纯×正常', pure & neg), ('纯×故障', pure & pos),
                    ('混×正常', mixed & neg), ('混×故障', mixed & pos)]:
        if m.sum():
            print(f"{'':<5}{name:<14}{m.sum():>6}{sc[m].mean():>10.3f}"
                  f"{np.median(sc[m]):>10.3f}{np.percentile(sc[m], 90):>10.3f}")
    # J分布
    print(f"{'':<5}J分布: J=0:{(J==0).sum()} J=1:{(J==1).sum()} J=2:{(J==2).sum()} J>=3:{(J>=3).sum()}")
