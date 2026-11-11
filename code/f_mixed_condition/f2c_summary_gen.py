# -*- coding: utf-8 -*-
"""重新生成f2c_summary.json（排除summary自身）"""
import json, glob, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
results = {}
for f in sorted(glob.glob('/root/autodl-tmp/logs_results/f2c_*.json')):
    if 'f2c_summary' in f:
        continue
    d = json.load(open(f))
    key = d['arm'] + '|' + d['dataset']
    if key not in results:
        results[key] = []
    results[key].append({
        'seed': d['seed'],
        'score': d['primary']['score'],
        'auc_eq': d['threshold_free']['auc_equal_weight'],
        'pr_auc': d['threshold_free']['pr_auc'],
    })

summary = {
    'experiment': 'F2c condition aggregation ablation summary (50 runs)',
    'protocol': 'G1窗均值/G2窗众数/G3逐token/G4前后两段/G5频率编码 x FD002/FD004 x 5种子, W=200, EP=20',
    'metrics': 'primary.score=统一分(threshold=P99 val), auc_eq=等权AUC, pr_auc=PR-AUC',
}
for key in sorted(results.keys()):
    vals = results[key]
    scores = [v['score'] for v in vals]
    aucs = [v['auc_eq'] for v in vals]
    arm, ds = key.split('|')
    g1_key = 'G1_mean|' + ds
    g1_mean = np.mean([v['score'] for v in results[g1_key]]) if g1_key in results else 0
    g1_auc = np.mean([v['auc_eq'] for v in results[g1_key]]) if g1_key in results else 0
    summary[key] = {
        'n_seeds': len(vals),
        'score_mean': round(float(np.mean(scores)), 4),
        'score_std': round(float(np.std(scores)), 4),
        'auc_eq_mean': round(float(np.mean(aucs)), 4),
        'auc_eq_std': round(float(np.std(aucs)), 4),
        'delta_score_vs_G1': round(float(np.mean(scores) - g1_mean), 4),
        'delta_auc_vs_G1': round(float(np.mean(aucs) - g1_auc), 4),
        'per_seed': {str(v['seed']): {'score': round(v['score'], 4), 'auc_eq': round(v['auc_eq'], 4)} for v in vals},
    }

for ds in ['fd002', 'fd004']:
    ranks = sorted([k for k in results if k.endswith(ds)],
                   key=lambda k: -summary[k]['score_mean'])
    summary['ranking_' + ds] = [k.split('|')[0] for k in ranks]

json.dump(summary, open('/root/autodl-tmp/logs_results/f2c_summary.json', 'w'), indent=2, ensure_ascii=False)
print('f2c_summary.json saved, ' + str(len(results)) + ' arms')
for ds in ['fd002', 'fd004']:
    print('--- ' + ds + ' ---')
    for arm in ['G1_mean', 'G2_mode', 'G3_token', 'G4_2seg', 'G5_freq']:
        key = arm + '|' + ds
        if key in summary:
            s = summary[key]
            print('  ' + arm + ': score=' + str(s['score_mean']) + '+-' + str(s['score_std']) +
                  ' auc=' + str(s['auc_eq_mean']) + ' dScore=' + str(s['delta_score_vs_G1']) +
                  ' dAUC=' + str(s['delta_auc_vs_G1']))
