# -*- coding: utf-8 -*-
"""
T2判定器: 探针上界预测器 4点验证 (文档2 §4-T2)
点: aero(已有) + DS02 + FD002 + FD004 (新探针)
判据: |probe_auc − 实测| < 0.08 (强版) 且 序关系一致 (Kendall τ=1)
弱版: 仅序关系一致 → "定性筛选器"
"""
import json, sys, os
import numpy as np
from scipy import stats as st
sys.stdout.reconfigure(encoding='utf-8')

OUT = '/root/autodl-tmp/logs_results'

points = []
# aero: 探针=channel_mean28+LR 0.5885 (aero_diag); 实测=E1 unified 0.6055 / E1 AUC 0.503-0.508
points.append({'dataset': 'aero_GasPath',
               'probe_auc': 0.5885, 'measured_unified': 0.6055, 'measured_auc': 0.5055,
               'probe_type': 'channel_mean28+LR'})
for ds in ['ds02', 'fd002', 'fd004']:
    fp = f'{OUT}/t2_probe_{ds}.json'
    if os.path.exists(fp):
        d = json.load(open(fp))
        points.append({'dataset': ds, 'probe_auc': d['test_auc_pooled'],
                       'probe_auc_eq': d.get('test_auc_equal_weight'),
                       'channel_mean_auc': d.get('channel_mean_auc_pooled'),
                       'probe_type': 'PCA100+LR'})
# 实测参考
ref = {'ds02': {'unified': 0.9221, 'auc_eq': None},  # e3_D_film; AUC从per-seed JSON读
       'fd002': {'unified': 0.7017, 'auc_eq': 0.5954},
       'fd004': {'unified': 0.7280, 'auc_eq': 0.6764}}
for p in points:
    r = ref.get(p['dataset'])
    if r:
        p['measured_unified'] = r['unified']
        p['measured_auc_eq'] = r['auc_eq']

# DS02实测AUC从e3 JSON读
e3_path = f'{OUT}/E3_工况处理四臂/e3_D_film_seed42.json'
if os.path.exists(e3_path):
    e3 = json.load(open(e3_path))
    for p in points:
        if p['dataset'] == 'ds02':
            p['measured_auc_pooled'] = e3.get('best_metrics_5', {}).get('auc_full') or e3.get('best_metrics', {}).get('auc_full')

print('=== T2: 探针上界预测器4点 ===')
print(f"{'数据集':<14}{'探针AUC':>9}{'实测unified':>12}{'实测AUC':>10}{'|探针-实测|':>12}")
for p in points:
    mu = p.get('measured_unified')
    ma = p.get('measured_auc_pooled') or p.get('measured_auc')
    diff = abs(p['probe_auc'] - mu) if mu is not None else None
    print(f"{p['dataset']:<14}{p['probe_auc']:>9}{mu if mu is not None else float('nan'):>12}"
          f"{ma if ma is not None else float('nan'):>10}{diff if diff is not None else float('nan'):>12.4f}")

# 序关系检验(探针AUC排序 vs 实测unified排序)
if len(points) >= 3:
    probe = [p['probe_auc'] for p in points]
    unif = [p.get('measured_unified') for p in points]
    if all(u is not None for u in unif):
        tau, p_tau = st.kendalltau(probe, unif)
        diffs = [abs(p['probe_auc'] - p['measured_unified']) for p in points]
        strong = all(d < 0.08 for d in diffs) and tau == 1.0 and p_tau < 0.05
        weak = (tau == 1.0) and p_tau < 0.05
        verdict = ('强版本: 上界估计器(20分钟探针预判300epoch微调收益上限)' if strong
                   else ('弱版本: 定性筛选器(可判断适用性, 不能预测数值)' if weak else '失败: 序关系不一致, aero_diag结论退为个案'))
        out = {'experiment': 'T2: 探针上界预测器4点验证',
               'points': points, 'kendall_tau': float(tau), 'p_tau': float(p_tau),
               'max_abs_diff_unified': round(float(max(diffs)), 4),
               'verdict': verdict}
        json.dump(out, open(f'{OUT}/t2_verdict.json', 'w', encoding='utf-8'),
                  indent=2, ensure_ascii=False, default=float)
        print(f'\nKendall τ(探针, 实测unified)={tau:.2f} (p={p_tau:.4f}); 最大|差|={max(diffs):.4f}')
        print('判定: ' + verdict)
    else:
        print('\n实测值不全, 补充后重跑')
