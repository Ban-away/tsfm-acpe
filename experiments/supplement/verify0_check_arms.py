# -*- coding: utf-8 -*-
"""verify0_check_arms.py — verify0_check 扩展到全部四臂 (A/B/C/D, seed42)。
目的：检验'混合窗分数塌缩否证'是否跨臂成立；C 臂应显示 inflation≈1 但性能最差。
纯 CPU 只读分析：读 E3_工况处理四臂 raw_scores_*.npz + h5 条件 + 冻结分箱边界。
输出：/root/autodl-tmp/logs_results/verify0_check_arms.json
"""
import numpy as np, json, h5py, sys
sys.stdout.reconfigure(encoding='utf-8')

BASE = '/root/autodl-tmp/logs_results'
E3 = f'{BASE}/E3_工况处理四臂'
ARMS = ['A_none', 'B_corrected', 'C_binmean', 'D_film']
SEED = 42
H5 = '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5'
WIN = 60

with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
W_all = np.vstack([W_dev, W_test]); unit = np.vstack([A_dev, A_test])[:, 0].astype(int)
ej = json.load(open(f'{BASE}/bin_edges.json', encoding='utf-8'))
edges = [np.array(ej['edges']['alt']), np.array(ej['edges']['Mach'])]

def strata_stats(sc, lb, pure, mixed):
    """返回 4 层的 n/均值/中位/P90/超阈数, 以及 θ"""
    neg = lb == 0; pos = lb == 1
    theta = float(np.percentile(sc[pure & neg], 99)) if (pure & neg).sum() else None
    out = {'theta': theta}
    for name, m in [('pure_normal', pure & neg), ('pure_fault', pure & pos),
                    ('mixed_normal', mixed & neg), ('mixed_fault', mixed & pos)]:
        if m.sum():
            out[name] = {
                'n': int(m.sum()),
                'mean': float(sc[m].mean()), 'median': float(np.median(sc[m])),
                'p90': float(np.percentile(sc[m], 90)),
                'over_theta': int((sc[m] > theta).sum()) if theta else None,
            }
        else:
            out[name] = {'n': 0}
    return out

result = {'experiment': 'verify0_check extended to all 4 arms (seed42)',
          'note': 'median/P90 为主指标(均值受重尾离群污染); over_theta 给出各层越过θ的窗数',
          'arms': {}}

for arm in ARMS:
    d = np.load(f'{E3}/raw_scores_{arm}_seed{SEED}.npz', allow_pickle=True)
    arm_units = {}
    p90_ratios, d_tpr, d_fpr = [], [], []
    for key in d.files:
        if not key.startswith('scores_'):
            continue
        u = int(key.split('_')[1])
        sc = d[f'scores_{u}'].astype(float); lb = d[f'labels_{u}'].astype(int)
        n_win = len(sc)
        w = W_all[unit == u][:n_win * WIN].reshape(n_win, WIN, W_all.shape[1])
        code = np.zeros((n_win, WIN), dtype=int)
        for i, c in enumerate((0, 1)):
            code = code * 3 + np.digitize(w[:, :, c], edges[i])
        J = (np.diff(code, axis=1) != 0).sum(axis=1)
        pure = J == 0; mixed = ~pure
        st = strata_stats(sc, lb, pure, mixed)
        st['J_ge1'] = int(mixed.sum()); st['n_win'] = n_win
        arm_units[f'u{u}'] = st
        # 汇总量(仅对有混合窗的机组)
        if st['mixed_normal'].get('n', 0) and st['pure_normal'].get('p90', 0) > 0:
            p90_ratios.append(st['mixed_normal']['p90'] / st['pure_normal']['p90'])
        if st['mixed_fault'].get('n', 0) and st['pure_fault'].get('n', 0):
            tpr_m = st['mixed_fault']['over_theta'] / st['mixed_fault']['n']
            tpr_p = st['pure_fault']['over_theta'] / st['pure_fault']['n']
            fpr_m = st['mixed_normal']['over_theta'] / max(st['mixed_normal']['n'], 1)
            fpr_p = st['pure_normal']['over_theta'] / max(st['pure_normal']['n'], 1)
            d_tpr.append(tpr_m - tpr_p); d_fpr.append(fpr_m - fpr_p)
    result['arms'][arm] = {
        'units': arm_units,
        'summary': {
            'p90_ratio_mixed_over_pure_normal_median': float(np.median(p90_ratios)) if p90_ratios else None,
            'p90_ratio_values': [round(float(x), 4) for x in p90_ratios],
            'delta_tpr_per_unit': [round(float(x), 4) for x in d_tpr],
            'delta_fpr_per_unit': [round(float(x), 4) for x in d_fpr],
            'delta_tpr_mean': float(np.mean(d_tpr)) if d_tpr else None,
            'delta_fpr_mean': float(np.mean(d_fpr)) if d_fpr else None,
        },
    }
    print(f"[{arm}] p90_ratio_med={result['arms'][arm]['summary']['p90_ratio_mixed_over_pure_normal_median']}, "
          f"dTPR_mean={result['arms'][arm]['summary']['delta_tpr_mean']}, "
          f"dFPR_mean={result['arms'][arm]['summary']['delta_fpr_mean']}", flush=True)

out = f'{BASE}/verify0_check_arms.json'
json.dump(result, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('WROTE', out)
