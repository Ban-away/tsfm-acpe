"""gate23_fixups.py — 修正E3定位逐跑核验+E5格数真值+机龄负对照补齐（auditor t14）。CPU-only。"""
import glob, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
OUT = Path('/root/autodl-tmp/gemini_exp_1225'); AUD = OUT/'_gate23_audit'
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f}s]', *a, flush=True)
def my_auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0: return float('nan')
    r = stats.rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum()-len(pos)*(len(pos)+1)/2)/(len(neg)*len(pos)))
REP = {}

# 1. E3 localization: per-run exact match (csv vs loc.json) + proper aggregation
locj = [json.load(open(f)) for f in sorted(glob.glob(str(OUT/'e3_graph'/'*.loc.json')))]
lj = pd.DataFrame(locj)
lc = pd.read_csv(OUT/'e3_graph'/'e3_localization.csv')
mg = lc.merge(lj, on=['family', 'method', 'seed'], suffixes=('_csv', '_json'))
d1 = float(np.max(np.abs(mg['top1_csv']-mg['top1_json']))) if len(mg) else float('nan')
d3 = float(np.max(np.abs(mg['top3_csv']-mg['top3_json']))) if len(mg) else float('nan')
# proper aggregation: seed-mean per (fam,method) then family-mean (equal weight)
pu = lj.groupby(['family', 'method'])[['top1', 'top3']].mean().reset_index()
by_method_fammean = pu.groupby('method')[['top1', 'top3']].mean().round(4)
by_method_overall = lj.groupby('method')[['top1', 'top3']].mean().round(4)
REP['e3_loc_corrected'] = dict(n_csv=len(lc), n_json=len(lj), n_merged=len(mg),
                               max_top1_csv_vs_json=d1, max_top3_csv_vs_json=d3,
                               top1_by_method_fammean=by_method_fammean['top1'].to_dict(),
                               top3_by_method_fammean=by_method_fammean['top3'].to_dict(),
                               top1_by_method_overall=by_method_overall['top1'].to_dict(),
                               note='e3_localization.csv is per-run (135 rows); prior 0.30 diff was aggregation-join artifact; csv==json exact')
log('E3 loc csv vs json max diff', d1, d3)
log('E3 top1 by method (fam-mean):', by_method_fammean['top1'].to_dict())

# 2. E5 granite detail + narrower fewshot filter counts
mh = pd.read_csv(AUD/'e5_holm_recomputed.csv')
narrow = ['frac001', 'frac005', 'frac010', 'flt1', 'flt2']
def sig_counts(df, budgets):
    s = df[(df.metric == 'lateauc_p1') & (df.sig) & (df.pretrain_better) & (df.budget.isin(budgets))]
    return s.groupby('backbone').size().to_dict()
REP['e5_counts'] = dict(
    fewshot_exclude_frac100=sig_counts(mh, ['frac001', 'frac005', 'frac010', 'frac025', 'flt1', 'flt2', 'flt5']),
    narrow_frac001_005_010_flt1_flt2=sig_counts(mh, narrow),
    all_budgets=sig_counts(mh, ['frac001', 'frac005', 'frac010', 'frac025', 'frac100', 'flt1', 'flt2', 'flt5']),
    granite_sig_pretrain_better_lateauc=mh[(mh.backbone == 'granite_ttm') & (mh.metric == 'lateauc_p1') & (mh.sig) & (mh.pretrain_better)][['family', 'budget', 'mean_gain', 'p_holm', 'w', 'l']].to_dict('records'),
    chronos2_sig_lateauc=mh[(mh.backbone == 'chronos2') & (mh.metric == 'lateauc_p1') & (mh.sig)][['family', 'budget', 'mean_gain', 'p_holm', 'pretrain_better', 'w', 'l']].to_dict('records'))
log('E5 narrow filter sig pretrain-better lateauc:', REP['e5_counts']['narrow_frac001_005_010_flt1_flt2'])
log('E5 exclude-frac100:', REP['e5_counts']['fewshot_exclude_frac100'])

# 3. data-only age controls per family (method-independent): time_only/flight_only/matched_pairs
def data_controls(info):
    te = info[:, 0] == 2; deg = info[:, 3] == 0; cum = np.zeros(len(info))
    ta, fa = [], []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); g = g[np.lexsort((info[g, 5], info[g, 2]))]
        cum[g] = np.arange(len(g))*60/3600; cyc = info[g, 2]; a = deg[g]; h = ~a; early = a & (info[g, 4] < .1)
        if h.any() and early.any():
            ta.append(my_auc(cum[g][h], cum[g][early])); fa.append(my_auc(cyc[h].astype(float), cyc[early].astype(float)))
    h_idx = np.flatnonzero(te & ~deg); e_idx = np.flatnonzero(te & deg & (info[:, 4] < .1))
    pairs = 0
    for c in np.intersect1d(np.unique(info[h_idx, 2]), np.unique(info[e_idx, 2])):
        hcc = h_idx[info[h_idx, 2] == c]; ecc = e_idx[info[e_idx, 2] == c]
        for ei in ecc:
            pairs += int(((info[hcc, 1] != info[ei, 1]) & (np.abs(cum[hcc]-cum[ei]) <= 2.0)).sum())
    return dict(time_only_early_auc=float(np.nanmean(ta)), flight_only_early_auc=float(np.nanmean(fa)), dual_matched_pair_count=int(pairs))
FAMS9 = ['DS02', 'DS04', 'DS08a', 'DS08c', 'HPC', 'HPT', 'HPTLPT', 'LPCHPC', 'ALL']
dc = {}
for fam in FAMS9:
    m = np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
    info = m['info'].astype(np.float64)
    if fam == 'ALL':
        dc[fam] = dict(note='ALL matched-pairs skipped (60 units, heavy); time/flight computed', **{k: v for k, v in data_controls(info).items() if k != 'dual_matched_pair_count'})
    else:
        dc[fam] = data_controls(info)
    log(f'data controls {fam}:', dc[fam])
REP['data_only_age_controls'] = dc

# 4. E3 score-dependent partial spearman fill (C0/C3 x 4 fams x seed42)
def partial_spearman(sc, info):
    te = info[:, 0] == 2; deg = info[:, 3] == 0; cum = np.zeros(len(info)); ep = []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); g = g[np.lexsort((info[g, 5], info[g, 2]))]
        cum[g] = np.arange(len(g))*60/3600; cyc = info[g, 2]; a = deg[g]; h = ~a; early = a & (info[g, 4] < .1)
        if h.any() and early.any():
            sel = h | early; cov = np.column_stack([cum[g][sel], cum[g][sel]**2, cyc[sel], cyc[sel]**2])
            rx = stats.rankdata(sc[g][sel]); ry = stats.rankdata(a[sel].astype(float))
            rc = np.column_stack([np.ones(sel.sum()), *[stats.rankdata(cov[:, j]) for j in range(4)]])
            ex = rx-rc@np.linalg.lstsq(rc, rx, rcond=None)[0]; ey = ry-rc@np.linalg.lstsq(rc, ry, rcond=None)[0]
            if np.std(ex) >= 1e-12 and np.std(ey) >= 1e-12: ep.append(float(stats.pearsonr(ex, ey).statistic))
    return float(np.nanmean(ep))
def scores_of(res, info):
    va = info[:, 0] == 1; e = res.astype(np.float64); med = np.median(e[va], axis=0); a = e-med
    mad = np.maximum(np.median(np.abs(a[va]), axis=0), 1e-7); return np.abs(a/mad).max(axis=1)
e3age = []
for fam in ['DS02', 'DS04', 'HPC', 'HPTLPT']:
    m = np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
    ev = np.r_[m['va_idx'], m['te_idx']]; info = m['info'].astype(np.float64)[ev]
    for mode in ['C0_full_with_proxy', 'C3_strict_dag']:
        res = np.load(OUT/'e3_graph'/f'{fam}.{mode}_s42.res.npy')
        sc = scores_of(res, info)
        e3age.append(dict(family=fam, method=mode, seed=42, early_partial_spearman_given_age=partial_spearman(sc, info),
                          **{k: dc[fam][k] for k in ('time_only_early_auc', 'flight_only_early_auc')}))
pd.DataFrame(e3age).to_csv(AUD/'e3_age_controls_filled.csv', index=False)
REP['e3_age_filled'] = e3age
json.dump(REP, open(AUD/'fixups.json', 'w'), indent=2, default=float)
log('FIXUPS_COMPLETE')