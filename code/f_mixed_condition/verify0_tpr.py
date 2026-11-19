# -*- coding: utf-8 -*-
"""
验证0（文档1前置闸门）：DS02混合窗TPR分层 + 分数通胀检验
问题1: 混合窗是漏检源吗 → ΔTPR = TPR_mixed − TPR_pure（显著负→是）
问题2: 分数"虚高"机制（文档1§2.2）成立吗 → 通胀比 = mean(sc_mixed)/mean(sc_pure)
        分别对normal/fault算：两者相等→纯平移（排序不变，F2a解释）；
        fault侧更低→漏检机制；两者>1→跨机组固定阈值风险
θ口径: 机组内纯窗负样本P99（transductive，与F2a一致）
功效检查: pooled混合故障窗总数（<50则按文档1退化为分数分布对比——本脚本已含）
"""
import numpy as np, json, glob, os, h5py, sys
sys.stdout.reconfigure(encoding='utf-8')

NPZ_DIR = '/root/autodl-tmp/logs_results/E3_工况处理四臂'
EDGES = '/root/autodl-tmp/logs_results/bin_edges.json'
H5 = '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5'
WIN = 60

with h5py.File(H5, 'r') as f:
    W_dev = f['W_dev'][:]; W_test = f['W_test'][:]
    A_dev = f['A_dev'][:]; A_test = f['A_test'][:]
W_all = np.vstack([W_dev, W_test]); unit = np.vstack([A_dev, A_test])[:, 0].astype(int)
edges_j = json.load(open(EDGES, encoding='utf-8'))
edges = [np.array(edges_j['edges']['alt']), np.array(edges_j['edges']['Mach'])]

def switch_count(W_unit, n_win):
    w = W_unit[:n_win * WIN].reshape(n_win, WIN, W_unit.shape[1])
    code = np.zeros((n_win, WIN), dtype=int)
    for i, c in enumerate((0, 1)):
        code = code * 3 + np.digitize(w[:, :, c], edges[i])
    return (np.diff(code, axis=1) != 0).sum(axis=1)

results = {}
for path in sorted(glob.glob(os.path.join(NPZ_DIR, 'raw_scores_*_seed*.npz'))):
    base = os.path.basename(path)
    arm = base.replace('raw_scores_', '').split('_seed')[0]
    seed = base.split('_seed')[1].replace('.npz', '')
    d = np.load(path, allow_pickle=True)
    units = sorted(int(k.split('_')[1]) for k in d.files if k.startswith('scores_'))
    per_unit = {}
    pooled = dict(tp_m=0, fn_m=0, tp_p=0, fn_p=0, sc_m_n=[], sc_p_n=[], sc_m_f=[], sc_p_f=[])
    for u in units:
        sc = d[f'scores_{u}'].astype(float)
        lb = d[f'labels_{u}'].astype(int)
        n_win = len(sc)
        J = switch_count(W_all[unit == u], n_win)
        pure = J == 0; mixed = ~pure; neg = lb == 0; pos = lb == 1
        if neg[pure].sum() == 0:
            continue
        theta = np.percentile(sc[pure & neg], 99)
        tpr_p = float((sc[pure & pos] > theta).mean()) if (pure & pos).sum() else float('nan')
        tpr_m = float((sc[mixed & pos] > theta).mean()) if (mixed & pos).sum() else float('nan')
        pooled['tp_p'] += int((sc[pure & pos] > theta).sum())
        pooled['fn_p'] += int((pure & pos).sum()) - int((sc[pure & pos] > theta).sum())
        if (mixed & pos).sum():
            pooled['tp_m'] += int((sc[mixed & pos] > theta).sum())
            pooled['fn_m'] += int((mixed & pos).sum()) - int((sc[mixed & pos] > theta).sum())
        if (mixed & neg).sum():
            pooled['sc_m_n'].append(float(sc[mixed & neg].mean()))
        if (pure & neg).sum():
            pooled['sc_p_n'].append(float(sc[pure & neg].mean()))
        if (mixed & pos).sum():
            pooled['sc_m_f'].append(float(sc[mixed & pos].mean()))
        if (pure & pos).sum():
            pooled['sc_p_f'].append(float(sc[pure & pos].mean()))
        per_unit[str(u)] = dict(
            n_mixed_fault=int((mixed & pos).sum()), n_pure_fault=int((pure & pos).sum()),
            tpr_pure=tpr_p, tpr_mixed=tpr_m,
            dtpr=(tpr_m - tpr_p) if not (np.isnan(tpr_p) or np.isnan(tpr_m)) else float('nan'),
        )
    valid = [v['dtpr'] for v in per_unit.values() if not np.isnan(v['dtpr'])]
    tpr_p_all = pooled['tp_p'] / max(1, pooled['tp_p'] + pooled['fn_p'])
    tpr_m_all = pooled['tp_m'] / max(1, pooled['tp_m'] + pooled['fn_m'])
    infl_n = float(np.mean(pooled['sc_m_n']) / np.mean(pooled['sc_p_n'])) if pooled['sc_m_n'] and pooled['sc_p_n'] else float('nan')
    infl_f = float(np.mean(pooled['sc_m_f']) / np.mean(pooled['sc_p_f'])) if pooled['sc_m_f'] and pooled['sc_p_f'] else float('nan')
    results[f'{arm}_s{seed}'] = dict(
        arm=arm, seed=seed,
        mean_dtpr=float(np.mean(valid)) if valid else float('nan'),
        n_units_valid=len(valid),
        n_units_dtpr_negative=int(sum(1 for v in valid if v < 0)),
        pooled_tpr_pure=tpr_p_all, pooled_tpr_mixed=tpr_m_all,
        pooled_dtp=tpr_m_all - tpr_p_all,
        n_mixed_fault_total=pooled['tp_m'] + pooled['fn_m'],
        n_pure_fault_total=pooled['tp_p'] + pooled['fn_p'],
        score_inflation_normal=infl_n, score_inflation_fault=infl_f,
        per_unit=per_unit,
    )

summary = {}
for arm in sorted({v['arm'] for v in results.values()}):
    runs = [v for v in results.values() if v['arm'] == arm]
    summary[arm] = dict(
        n_seeds=len(runs),
        seeds=[r['seed'] for r in runs],
        mean_dtpr=float(np.mean([r['mean_dtpr'] for r in runs])),
        mean_dtpr_sd=float(np.std([r['mean_dtpr'] for r in runs])),
        pooled_dtp_mean=float(np.mean([r['pooled_dtp'] for r in runs])),
        n_mixed_fault_mean=float(np.mean([r['n_mixed_fault_total'] for r in runs])),
        inflation_normal=float(np.mean([r['score_inflation_normal'] for r in runs])),
        inflation_fault=float(np.mean([r['score_inflation_fault'] for r in runs])),
    )

# 配对显著性: D臂 ΔTPR per-seed vs 0
from scipy import stats as st
d_runs = [v for v in results.values() if v['arm'] == 'D_film']
if len(d_runs) >= 5:
    t_d, p_d = st.ttest_1samp([r['mean_dtpr'] for r in d_runs], 0)
    summary['D_film_ttest_vs0'] = {'t': round(float(t_d), 3), 'p': round(float(p_d), 5)}

out = dict(
    experiment='验证0: DS02混合窗TPR分层+分数通胀(裁决文档1 MoC-R/A2前提)',
    strata='J_w=0纯/J_w>=1混合(alt/Mach 3x3训练分位), θ=机组内纯窗负样本P99(transductive)',
    questions={
        'Q1_漏检源': 'ΔTPR显著负→混合窗是漏检源→文档1全速推进',
        'Q2_虚高机制': '通胀比normal≈fault且>1→纯平移(排序不变,跨机组阈值风险); fault侧<normal→漏检机制; ≈1→无通胀',
    },
    power_note='混合故障窗pooled总数若<50, ΔTPR功效不足, 以分数通胀比为准口径',
    runs=results, summary=summary,
)
json.dump(out, open('/root/autodl-tmp/logs_results/verify0_tpr.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)

print('=== 验证0: 逐臂汇总 ===')
for arm, s in summary.items():
    if arm == 'D_film_ttest_vs0':
        continue
    print(f"{arm}: meanΔTPR={s['mean_dtpr']:+.4f}±{s['mean_dtpr_sd']:.4f}, "
          f"pooledΔTP={s['pooled_dtp_mean']:+.4f}, 混合故障窗n={s['n_mixed_fault_mean']:.0f}, "
          f"通胀比 n={s['inflation_normal']:.3f} / f={s['inflation_fault']:.3f}")
if 'D_film_ttest_vs0' in summary:
    print('D臂单样本t(vs 0):', summary['D_film_ttest_vs0'])
print('\n已存: verify0_tpr.json')
