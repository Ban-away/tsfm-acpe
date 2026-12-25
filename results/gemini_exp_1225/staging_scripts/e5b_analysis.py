"""e5b_analysis.py — E5b干净预训练消融：同架构 flowstate vs random_flowstate、tirex2 vs random_tirex2。
唯一变量=预训练vs随机（同架构同pca_dim）。机组级配对Holm。分离预训练效应vs架构效应。
若预训练显著优→护城河（预训练驱动）成立；若仅架构优预训练不显著→诚实界定架构特异冷启动优势。
"""
import sys, glob, json
sys.path.insert(0, '/root/autodl-tmp/gemini_exp_1225/code')
import numpy as np, pandas as pd
from pathlib import Path
from src.utils.stats_tests import compare_paired, holm_bonferroni

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
d = OUT / 'e5_tsfm_zoo'
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d / '*_s*.unit.csv')))], ignore_index=True)
df['kind'] = df.method.str.split('__').str[0]
df['budget'] = df.method.str.split('__').str[1]
pu = df.groupby(['family', 'kind', 'budget', 'unit'], as_index=False).mean(numeric_only=True)
fams = ['DS02', 'DS04', 'HPC', 'HPTLPT']
budgets = ['frac001', 'frac005', 'frac010', 'frac025', 'frac100', 'flt1', 'flt2', 'flt5']
fewshot = ['frac001', 'frac005', 'frac010', 'flt1', 'flt2']
pairs = [('flowstate', 'random_flowstate'), ('tirex2', 'random_tirex2')]

rows = []
for pre, rnd in pairs:
    for fam in fams:
        for btag in budgets:
            a = pu[(pu.family == fam) & (pu.kind == pre) & (pu.budget == btag)].set_index('unit')
            b = pu[(pu.family == fam) & (pu.kind == rnd) & (pu.budget == btag)].set_index('unit')
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 2:
                continue
            for metric, hib in [('lateauc_p1', True), ('dynerr', False)]:
                r = compare_paired(a.loc[common, metric].values, b.loc[common, metric].values, higher_is_better=hib)
                rows.append({'pretrained': pre, 'random_ctrl': rnd, 'family': fam, 'budget': btag, 'metric': metric,
                             'fewshot': btag in fewshot, 'n_units': r['n'], 'mean_gain': r['mean_gain'],
                             'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi'], 'p_wilcoxon': r['p_wilcoxon'],
                             'w': r['w'], 't': r['t'], 'l': r['l']})
if not rows:
    print('E5b no paired runs yet (random_flowstate/random_tirex2 missing)'); sys.exit(0)
h = pd.DataFrame(rows)
h['p_holm'] = 1.0
for (pre, rnd), grp in h.groupby(['pretrained', 'random_ctrl']):
    for metric in ['lateauc_p1', 'dynerr']:
        idx = grp[grp.metric == metric].index
        if len(idx):
            h.loc[idx, 'p_holm'] = holm_bonferroni(h.loc[idx, 'p_wilcoxon'].tolist())
h['sig'] = h.p_holm < 0.05
h['pretrain_better'] = h.mean_gain > 0
h.to_csv(d / 'e5b_clean_pretrain_ablation_holm.csv', index=False)
print('=== E5b 干净预训练消融（同架构 pretrained vs random）lateauc_p1 ===')
for pre, rnd in pairs:
    sub = h[(h.pretrained == pre) & (h.metric == 'lateauc_p1')]
    fs = sub[sub.fewshot]
    sig = sub[sub.sig]; better = sig[sig.pretrain_better]; worse = sig[~sig.pretrain_better]
    print(f'{pre} vs {rnd}: 全预算sig={len(sig)} pretrain_better={len(better)} random_better={len(worse)}; few-shot sig={len(fs[fs.sig])} better={len(fs[fs.sig & fs.pretrain_better])}')
    if len(better):
        print('  预训练显著优:', better[['family', 'budget', 'mean_gain', 'p_holm', 'w', 'l']].round(4).values.tolist())
print('=== dynerr 干净消融显著优 ===')
db = h[(h.metric == 'dynerr') & h.sig & h.pretrain_better]
print(db[['pretrained', 'family', 'budget', 'mean_gain', 'p_holm']].round(5).to_string(index=False))
json.dump({'pairs': [list(p) for p in pairs], 'sig_lateauc_pretrain_better': int(len(h[(h.metric=='lateauc_p1')&h.sig&h.pretrain_better]))}, open(OUT/'e5b_summary.json','w'))
print('E5B_ANALYSIS_DONE')
