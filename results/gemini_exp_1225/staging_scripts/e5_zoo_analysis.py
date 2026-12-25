"""e5_zoo_analysis.py — 全9骨干zoo少样本护城河检验：各预训练骨干 vs random_chronos2 机组级配对Holm。
检验设计防坑：chronos2核心阴性后，测flowstate/tirex/moirai2/sundial/granite/moment/timesfm是否更强。
诚实报告方向（mean_gain>0=预训练更优）；全阴性则界定边界。"""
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
pretrain_bks = ['chronos2', 'flowstate', 'tirex2', 'moirai2', 'sundial', 'timesfm25', 'granite_ttm', 'moment']

rows = []
for bk in pretrain_bks:
    for fam in fams:
        for btag in budgets:
            a = pu[(pu.family == fam) & (pu.kind == bk) & (pu.budget == btag)].set_index('unit')
            b = pu[(pu.family == fam) & (pu.kind == 'random_chronos2') & (pu.budget == btag)].set_index('unit')
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 2:
                continue
            for metric, hib in [('lateauc_p1', True), ('dynerr', False)]:
                r = compare_paired(a.loc[common, metric].values, b.loc[common, metric].values, higher_is_better=hib)
                rows.append({'backbone': bk, 'family': fam, 'budget': btag, 'metric': metric,
                             'fewshot': btag in fewshot, 'n_units': r['n'], 'mean_gain': r['mean_gain'],
                             'ci_lo': r['ci_lo'], 'ci_hi': r['ci_hi'], 'p_wilcoxon': r['p_wilcoxon'],
                             'w': r['w'], 't': r['t'], 'l': r['l']})
h = pd.DataFrame(rows)
# Holm per backbone×metric family of tests
h['p_holm'] = 1.0
for bk in pretrain_bks:
    for metric in ['lateauc_p1', 'dynerr']:
        idx = h[(h.backbone == bk) & (h.metric == metric)].index
        if len(idx):
            h.loc[idx, 'p_holm'] = holm_bonferroni(h.loc[idx, 'p_wilcoxon'].tolist())
h['sig'] = h.p_holm < 0.05
h['pretrain_better'] = h.mean_gain > 0
h.to_csv(d / 'e5_zoo_holm_all.csv', index=False)

print('=== 全zoo少样本护城河：各骨干 vs random，Holm<.05显著格方向汇总 ===')
for bk in pretrain_bks:
    sub = h[(h.backbone == bk) & (h.metric == 'lateauc_p1') & (h.fewshot)]
    sig = sub[sub.sig]
    better = sig[sig.pretrain_better]
    worse = sig[~sig.pretrain_better]
    print(f'{bk:14s} few-shot lateauc: sig={len(sig)}/{len(sub)} pretrain_better={len(better)} random_better={len(worse)}')
    if len(better):
        print('   pretrain显著更优格:', better[['family', 'budget', 'mean_gain', 'p_holm']].round(4).values.tolist())
print('\n=== 全预算 lateauc 显著更优格（含全量） ===')
allbetter = h[(h.metric == 'lateauc_p1') & h.sig & h.pretrain_better]
print(allbetter[['backbone', 'family', 'budget', 'mean_gain', 'p_holm', 'w', 'l']].round(4).to_string(index=False))
print('\n=== dynerr 少样本显著更优格 ===')
dbetter = h[(h.metric == 'dynerr') & h.sig & h.pretrain_better & h.fewshot]
print(dbetter[['backbone', 'family', 'budget', 'mean_gain', 'p_holm']].round(5).to_string(index=False))
json.dump({'total_cells': len(h), 'sig_lateauc_fewshot_pretrain_better': int(len(h[(h.metric=='lateauc_p1')&h.sig&h.pretrain_better&h.fewshot]))},
          open(OUT / 'e5_zoo_summary.json', 'w'))
print('ZOO_ANALYSIS_DONE')
