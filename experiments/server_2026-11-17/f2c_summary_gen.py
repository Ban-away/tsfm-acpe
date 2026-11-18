# -*- coding: utf-8 -*-
import json, glob, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
results = {}
for f in sorted(glob.glob('/root/autodl-tmp/logs_results/f2c_*.json')):
    d = json.load(open(f))
    arm = d['arm']; ds = d['dataset']
    key = arm + '|' + ds
    if key not in results: results[key] = []
    results[key].append(d['primary']['score'])
summary = {'experiment': 'F2c condition aggregation ablation summary',
           'protocol': 'G1/G2/G3/G4/G5 x FD002/FD004 x 5 seeds'}
for key in sorted(results.keys()):
    vals = results[key]
    arm, ds = key.split('|')
    g1_key = 'G1_mean|' + ds
    g1_mean = np.mean(results[g1_key]) if g1_key in results else 0
    summary[key] = {
        'n_seeds': len(vals),
        'score_mean': round(float(np.mean(vals)), 4),
        'score_std': round(float(np.std(vals)), 4),
        'delta_vs_G1': round(float(np.mean(vals) - g1_mean), 4),
        'per_seed': [round(v, 4) for v in vals],
    }
json.dump(summary, open('/root/autodl-tmp/logs_results/f2c_summary.json', 'w'), indent=2)
print('f2c_summary.json saved')
for ds in ['fd002', 'fd004']:
    print('--- ' + ds + ' ---')
    for arm in ['G1_mean', 'G2_mode', 'G3_token', 'G4_2seg', 'G5_freq']:
        key = arm + '|' + ds
        if key in summary:
            s = summary[key]
            print('  ' + arm + ': ' + str(s['score_mean']) + '+-' + str(s['score_std']) + ' (d=' + str(s['delta_vs_G1']) + ')')
