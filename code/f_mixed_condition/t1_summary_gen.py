# -*- coding: utf-8 -*-
"""
T1判定器(修复版): G6/G7 vs G1/G5 — 按种子严格对齐的配对检验"""
import json, glob, sys, os
import numpy as np
from scipy import stats as st
sys.stdout.reconfigure(encoding='utf-8')

OUT = '/root/autodl-tmp/logs_results'
SEEDS = [42, 123, 456, 789, 2024]

f2c = json.load(open(f'{OUT}/f2c_summary.json', encoding='utf-8'))
# t1: {arm|ds: {seed: score}}
t1 = {}
for f in sorted(glob.glob(f'{OUT}/t1_*.json')):
    d = json.load(open(f))
    t1.setdefault(f"{d['arm']}|{d['dataset']}", {})[int(d['seed'])] = d['primary']['score']

summary = {'experiment': 'T1: 条件编码2×2补空格判定(G6超集/G7连续形状)',
           'reference': 'G1/G5复用f2c_summary.json(W=30/EP=200实际协议)',
           'arms': {}}
for key in sorted(t1.keys()):
    arm, ds = key.split('|')
    per_seed = t1[key]
    if len(per_seed) < 5:
        summary['arms'][key] = {'n_seeds': len(per_seed), 'incomplete': True}
        continue
    vals = [per_seed[s] for s in SEEDS]
    g1 = f2c[f'G1_mean|{ds}']['score_mean']
    g5 = f2c[f'G5_freq|{ds}']['score_mean']
    summary['arms'][key] = {
        'n_seeds': 5,
        'score_mean': round(float(np.mean(vals)), 4),
        'score_std': round(float(np.std(vals)), 4),
        'delta_vs_G1': round(float(np.mean(vals)) - g1, 4),
        'delta_vs_G5': round(float(np.mean(vals)) - g5, 4),
        'G1_ref': g1, 'G5_ref': g5,
        'per_seed': {str(s): round(per_seed[s], 4) for s in SEEDS},
    }

# 配对t(vs G1, 按种子对齐)
tests = []
for ds in ['fd002', 'fd004']:
    g1s = np.array([f2c[f'G1_mean|{ds}']['per_seed'][str(s)]['score'] for s in SEEDS])
    for arm in ['G7_meanstd', 'G6_concat']:
        k = f'{arm}|{ds}'
        if k in t1 and len(t1[k]) == 5:
            b = np.array([t1[k][s] for s in SEEDS])
            t, p = st.ttest_rel(b, g1s)
            dz = (b - g1s).mean() / (np.std(b - g1s, ddof=1) + 1e-12)
            tests.append({'dataset': ds, 'comparison': f'{arm} vs G1',
                          'delta': round(float((b - g1s).mean()), 4),
                          't': round(float(t), 3), 'p': round(float(p), 5),
                          'dz': round(float(dz), 2)})
pv = [t_['p'] for t_ in tests]
if pv:
    order = np.argsort(pv); m = len(pv); holm = [0.0] * m; run_max = 0.0
    for r, i in enumerate(order):
        run_max = max(run_max, (m - r) * pv[i]); holm[i] = min(1.0, run_max)
    for t_, h in zip(tests, holm):
        t_['p_holm'] = round(h, 5); t_['sig'] = h < 0.05
summary['paired_tests'] = tests

sanity = {}
for ds in ['fd002', 'fd004']:
    k = f'G6_concat|{ds}'
    if k in summary['arms'] and not summary['arms'][k].get('incomplete'):
        a = summary['arms'][k]
        floor_ = max(a['G1_ref'], a['G5_ref']) - 0.01
        sanity[ds] = {'G6': a['score_mean'], 'floor': round(floor_, 4),
                      'pass': bool(a['score_mean'] >= floor_)}
summary['superset_sanity'] = sanity

verdict = []
for ds in ['fd002', 'fd004']:
    g7 = summary['arms'].get(f'G7_meanstd|{ds}')
    g6 = summary['arms'].get(f'G6_concat|{ds}')
    if not g7 or g7.get('incomplete'):
        continue
    t7 = next((t_ for t_ in tests if t_['dataset'] == ds and 'G7' in t_['comparison']), None)
    sig7 = bool(t7 and t7.get('sig'))
    if sig7 and g7['score_mean'] >= g7['G5_ref'] - 0.01:
        verdict.append(f'{ds}: G7显著优于G1且≥G5−0.01 → "形状+连续"设计规则成立')
    elif (not sig7) and g6 and not g6.get('incomplete') and abs(g6['score_mean'] - g6['G5_ref']) <= 0.01:
        verdict.append(f'{ds}: G7不显著且G6≈G5 → 离散化正则解释')
    elif g7['score_mean'] < g7['G1_ref']:
        verdict.append(f'{ds}: G7<G1 → 形状需离散化(弱结论; G5在该集降级为待复核)')
    else:
        verdict.append(f"{ds}: G7={g7['score_mean']}(ΔG1={g7['delta_vs_G1']:+.4f}, ΔG5={g7['delta_vs_G5']:+.4f}, "
                       f"{'显著' if sig7 else '不显著'}) G6={g6['score_mean'] if g6 and not g6.get('incomplete') else 'NA'} → 中间态, 如实报")
summary['verdict'] = verdict

json.dump(summary, open(f'{OUT}/t1_summary.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('=== T1判定 ===')
for k, v in summary['arms'].items():
    if v.get('incomplete'):
        print(f'{k}: 不完整({v["n_seeds"]}/5)')
    else:
        print(f"{k}: {v['score_mean']}±{v['score_std']} (ΔG1={v['delta_vs_G1']:+.4f}, ΔG5={v['delta_vs_G5']:+.4f})")
print('\n配对检验(vs G1, Holm 4检验族):')
for t_ in tests:
    print(f"  {t_['dataset']} {t_['comparison']}: Δ={t_['delta']:+.4f}, t={t_['t']}, "
          f"Holm p={t_['p_holm']}, dz={t_['dz']}, {'显著' if t_['sig'] else '不显著'}")
print('\n健全性(G6≥max(G1,G5)−0.01): ' + json.dumps(sanity))
print('归因判定:')
for v in verdict:
    print('  ' + v)
