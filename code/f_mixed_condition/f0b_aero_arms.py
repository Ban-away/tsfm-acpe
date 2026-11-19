# -*- coding: utf-8 -*-
"""F0-b航发四臂汇总: E1(FiLM)/E2(无FiLM)/E3(机载残差)/E4(Mahalanobis) + 温度对照
在E1/E2×5种子完成后运行。E3/E4为确定性单跑(零训练)。"""
import json, os, sys, glob, re
import numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

OUT = "/root/autodl-tmp/logs_results"
BASE = "/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines"
TEST = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTesting', 'Noise0')
SEEDS = [42, 123, 456, 789, 2024]

# ==== E1/E2 (5种子) ====
arms = {}
for arm in ['E1_film', 'E2_nofcond']:
    runs = []
    for s in SEEDS:
        fp = f"{OUT}/aero_f0b_{arm}_s{s}.json"
        assert os.path.exists(fp), f"缺{fp}"
        runs.append(json.load(open(fp)))
    unified = [r['window_level']['unified'] for r in runs]
    auc = [r['window_level']['auc'] for r in runs]
    flight = [r['flight_level']['auc'] for r in runs]
    arms[arm] = {
        'n_seeds': len(runs),
        'unified_mean': round(float(np.mean(unified)), 4), 'unified_std': round(float(np.std(unified)), 4),
        'auc_mean': round(float(np.mean(auc)), 4), 'auc_std': round(float(np.std(auc)), 4),
        'flight_auc_mean': round(float(np.mean(flight)), 4),
        'per_seed': {str(r['seed']): {'unified': r['window_level']['unified'], 'auc': r['window_level']['auc'],
                                      'flight_auc': r['flight_level']['auc']} for r in runs},
        'per_file': runs[0]['per_file'],
        'protocol_note': runs[0]['protocol_note'],
    }

# ==== E3/E4 (确定性单跑) ====
for arm in ['E3_residual', 'E4_mahal']:
    d = json.load(open(f"{OUT}/aero_f0b_{arm}.json"))
    arms[arm] = {
        'deterministic_single': True,
        'unified': d['window_level']['unified'], 'auc': d['window_level']['auc'],
        'flight_auc': d['flight_level']['auc'],
        'file_scores': d['file_scores'],
    }

# ==== E1 vs E2 配对t检验(按种子) ====
e1u = np.array([arms['E1_film']['per_seed'][str(s)]['unified'] for s in SEEDS])
e2u = np.array([arms['E2_nofcond']['per_seed'][str(s)]['unified'] for s in SEEDS])
e1a = np.array([arms['E1_film']['per_seed'][str(s)]['auc'] for s in SEEDS])
e2a = np.array([arms['E2_nofcond']['per_seed'][str(s)]['auc'] for s in SEEDS])
t_u, p_u = stats.ttest_rel(e1u, e2u)
t_a, p_a = stats.ttest_rel(e1a, e2a)
paired = {
    'E1_vs_E2_unified': {'delta_mean': round(float(e1u.mean() - e2u.mean()), 4),
                         't': round(float(t_u), 3), 'p': round(float(p_u), 5)},
    'E1_vs_E2_auc': {'delta_mean': round(float(e1a.mean() - e2a.mean()), 4),
                     't': round(float(t_a), 3), 'p': round(float(p_a), 5)},
}

# ==== 温度对照: 各臂按温度分组的flight级AUC ====
# 测试文件温度(E3/E4需从原始数据重估: col5开尔文-273.15)
import torch as _torch
_cal = _torch.load('/root/autodl-tmp/aero_features.pt', weights_only=False)['meta']['temp_cal']
def temp_of_file(fn):
    with open(os.path.join(TEST, fn)) as f:
        rows = [l.split(',') for l in f.readlines()[:300]]
    col5 = [float(r[5].strip()) for r in rows]
    return _cal['slope'] * float(np.median(col5)) + _cal['intercept']  # 标定后摄氏(与E1/E2 per_file一致)

file_temp = {}
for fn in os.listdir(TEST):
    if fn.startswith('Test') and fn.endswith('.txt'):
        file_temp[fn] = temp_of_file(fn)

def bucket_auc(scores_by_file):
    """scores_by_file: {fn: score}; 按温度三分位分组(低/中/高)算flight AUC"""
    items = [(file_temp[fn], sc, 0 if 'Non' in fn else 1) for fn, sc in scores_by_file.items()]
    temps = np.array([i[0] for i in items])
    q1, q2 = np.percentile(temps, [33.3, 66.7])
    out = {}
    for name, lo, hi in [('low', -999, q1), ('mid', q1, q2), ('high', q2, 999)]:
        grp = [(sc, l) for t, sc, l in items if lo <= t <= hi]
        if len(set(l for _, l in grp)) > 1:
            ys = [l for _, l in grp]; ss = [sc for sc, _ in grp]
            from sklearn.metrics import roc_auc_score
            out[name] = {'n_files': len(grp), 'auc': round(float(roc_auc_score(ys, ss)), 4)}
    return out, {'q1': round(float(q1), 1), 'q2': round(float(q2), 1)}

temp_contrast = {'file_temps_c': {fn: round(t, 1) for fn, t in sorted(file_temp.items())},
    'temp_scale_note': '标定后摄氏=col5×%.4f%+.2f(R2=1.0000), 与E1/E2 per_file.temp_c同口径; v1版曾用col5-273.15(偏+14.95, 分桶不变因单调平移)' % (_cal['slope'], _cal['intercept'])}

# E1/E2: 用per_file (取种子42)
for arm in ['E1_film', 'E2_nofcond']:
    sbf = {p['file']: p['mean_score'] for p in arms[arm]['per_file']}
    b, qs = bucket_auc(sbf)
    temp_contrast[arm] = {'flight_auc_by_temp_bucket': b, 'note': 'seed42'}

# E3/E4: file_scores
for arm in ['E3_residual', 'E4_mahal']:
    b, qs = bucket_auc(arms[arm]['file_scores'])
    temp_contrast[arm] = {'flight_auc_by_temp_bucket': b}

temp_contrast['bucket_q'] = qs

# ==== 汇总 ====
e1_m = arms['E1_film']['unified_mean']; e2_m = arms['E2_nofcond']['unified_mean']
e3_m = arms['E3_residual']['unified']; e4_m = arms['E4_mahal']['unified']
delta = e1_m - e2_m
concl = [f"四臂统一分: E1(FiLM)={e1_m}±{arms['E1_film']['unified_std']}, E2(无FiLM)={e2_m}±{arms['E2_nofcond']['unified_std']}, "
         f"E3(机载残差)={e3_m}, E4(Mahalanobis)={e4_m}",
         f"E1-E2 Δ={delta:+.4f} (配对t={paired['E1_vs_E2_unified']['t']}, p={paired['E1_vs_E2_unified']['p']})"]
if delta > 0 and paired['E1_vs_E2_unified']['p'] < 0.05:
    concl.append('FiLM条件编码在航发温度变动下显著增益')
elif delta > 0:
    concl.append('FiLM方向为正但未达显著(n=5)')
elif delta < 0:
    concl.append('FiLM无增益(方向为负), 与DS02侧δ≈0结论一致性需讨论')
concl.append('测试温度范围见file_temps_c(与训练温度范围的外推程度决定温度对照的解释力)')

out = {
    'experiment': 'F0-b GasPath four-arm comparison + temperature contrast (v4 frozen-encoder E1/E2)',
    'test_set': {'n_test_windows': arms['E1_film']['per_file'] and sum(p['n_windows'] for p in arms['E1_film']['per_file']),
                 'n_files': len(file_temp), 'W': 3000, 'noise': 'Noise0'},
    'arms': arms,
    'E1_vs_E2_paired_ttest': paired,
    'temperature_contrast': temp_contrast,
    'conclusion': '；'.join(concl),
}
json.dump(out, open(f"{OUT}/f0b_aero_arms.json", 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('=== 四臂汇总 ===')
for line in concl:
    print(line)
print('\n温度分桶AUC:')
for arm in ['E1_film', 'E2_nofcond', 'E3_residual', 'E4_mahal']:
    print(f"  {arm}: {json.dumps(temp_contrast[arm]['flight_auc_by_temp_bucket'])}")
print('\n已归档: f0b_aero_arms.json')
