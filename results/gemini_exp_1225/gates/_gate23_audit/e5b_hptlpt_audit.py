"""e5b_hptlpt_audit.py — E5b全4集（含HPTLPT补全）干净同架构消融独立审计。CPU-only。自实现指标。"""
import glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
OUT = Path('/root/autodl-tmp/gemini_exp_1225'); AUD = OUT/'_gate23_audit'
D = OUT/'e5_tsfm_zoo'; RTOL, ATOL = 1e-6, 1e-9
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:6.1f}s]', *a, flush=True)
def my_auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0: return float('nan')
    r = stats.rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum()-len(pos)*(len(pos)+1)/2)/(len(neg)*len(pos)))
def my_scores(res, va, sb=None):
    e = np.asarray(res, np.float64)
    if sb is not None: e = e/np.maximum(np.asarray(sb, np.float64), 1e-4)
    med = np.median(e[va], axis=0); a = e-med
    mad = np.maximum(np.median(np.abs(a[va]), axis=0), 1e-7)
    return np.abs(a/mad).max(axis=1)
def my_events(v, cyc, thr, k=3):
    bad = v > thr; n = len(bad); act = np.zeros(n, bool)
    if n >= k:
        ok = np.ones(n-k+1, bool)
        for j in range(k): ok &= bad[j:j+n-k+1]
        ok &= (cyc[k-1:] == cyc[:n-k+1]); act[k-1:] = ok
    return act & ~np.r_[False, act[:-1]]
def my_unit(fam, method, seed, res, info, dyn, secs, he, sb=None):
    va = info[:, 0] == 1; te = info[:, 0] == 2
    sc = my_scores(res, va, sb); thr = float(np.quantile(sc[va], .99, method='higher'))
    ae = np.abs(res).mean(axis=1); deg = info[:, 3] == 0; rows = []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); q = info[g]; a = deg[g]; h = ~a; d = dyn[g]
        v = sc[g]; er = ae[g]; ev = my_events(v, q[:, 2], thr)
        fh = float(secs[g][ev & a].min()/3600) if (ev & a).any() else float('nan')
        ft = int((v[h] > thr).sum()); fd = int((v[h & d] > thr).sum())
        rows.append(dict(family=fam, method=method, seed=int(seed), unit=int(u),
            err=float(er[h].mean()), dynerr=float(er[h & d].mean()) if (h & d).any() else np.nan,
            lateauc_p1=my_auc(v[h], v[a & (q[:, 4] >= .1)]), earlyauc_p1=my_auc(v[h], v[a & (q[:, 4] < .1)]),
            fp100=float(ev[h].mean()*6000) if h.any() else np.nan,
            by10=int(np.isfinite(fh) and fh <= 10), clean10=int(np.isfinite(fh) and fh <= 10 and ev[h].sum() == 0),
            dyn_fp_share=float(fd/ft) if ft > 0 else np.nan, thr=thr))
    return pd.DataFrame(rows)
B = {}
def bundle(fam):
    if fam not in B:
        m = np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
        ev = np.r_[m['va_idx'].astype(np.int64), m['te_idx'].astype(np.int64)]
        B[fam] = dict(info=m['info'].astype(np.float64)[ev], dyn=m['dyn'].astype(bool)[ev],
                      secs=m['secs'].astype(np.float64)[ev], he=m['half_early'].astype(bool)[ev])
    return B[fam]
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']; SEEDS = [42, 123, 789]
BUDGETS = ['frac001', 'frac005', 'frac010', 'frac025', 'frac100', 'flt1', 'flt2', 'flt5']
KINDS = ['flowstate', 'random_flowstate', 'tirex2', 'random_tirex2']
worst = {}; mism = []; dfs = []; n = 0; pca_meta = {}; div = 0
for fam in FAMS:
    b = bundle(fam)
    for kind in KINDS:
        for bud in BUDGETS:
            for seed in SEEDS:
                tag = f'{fam}.{kind}__{bud}_s{seed}'
                rp = D/f'{tag}.res.npy'; up = D/f'{tag}.unit.csv'
                if not rp.exists() or not up.exists(): mism.append(dict(run=tag, issue='missing')); continue
                res = np.load(rp); sbp = D/f'{tag}.scale_b.npy'; sb = np.load(sbp) if sbp.exists() else None
                if not np.isfinite(res).all(): mism.append(dict(run=tag, issue='nonfinite'))
                mine = my_unit(fam, f'{kind}__{bud}', seed, res, b['info'], b['dyn'], b['secs'], b['he'], sb)
                ref = pd.read_csv(up); dfs.append(ref)
                mg = ref.merge(mine, on=['family', 'method', 'seed', 'unit'], suffixes=('_r', '_m'))
                if len(mg) != len(ref): mism.append(dict(run=tag, issue='row mismatch'))
                for c in mine.columns:
                    if c in ('family', 'method', 'seed', 'unit') or c+'_r' not in mg.columns: continue
                    a = mg[c+'_r'].to_numpy(float); bb = mg[c+'_m'].to_numpy(float)
                    ok = np.isclose(a, bb, rtol=RTOL, atol=ATOL, equal_nan=True)
                    rel = np.abs(a-bb)/np.maximum(np.abs(a), 1e-30); rel[~np.isfinite(a) & ~np.isfinite(bb)] = 0
                    worst[c] = max(worst.get(c, 0.0), float(np.nanmax(rel)) if len(rel) else 0)
                    if not ok.all(): mism.append(dict(run=tag, metric=c, n_bad=int((~ok).sum())))
                pt = D/f'{tag}.pt'
                if pt.exists():
                    m = torch.load(pt, map_location='cpu', weights_only=False).get('meta', {})
                    pca_meta.setdefault(kind, set()).add(m.get('pca_dim'))
                    if m.get('diverged', False): div += 1; mism.append(dict(run=tag, issue='DIVERGED'))
                n += 1
log(f'recompute {n} runs (4 fams), mismatches={len(mism)}, diverged={div}, worst dynerr={worst.get("dynerr",0):.2e} lateauc={worst.get("lateauc_p1",0):.2e}')
ut = pd.concat(dfs, ignore_index=True)
ut['kind'] = ut.method.str.split('__').str[0]; ut['budget'] = ut.method.str.split('__').str[1]
pu = ut.groupby(['family', 'kind', 'budget', 'unit'], as_index=False).mean(numeric_only=True)
def wilp(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0 or not np.any(d != 0): return 1.0
    try: return float(stats.wilcoxon(d, zero_method='wilcox').pvalue)
    except ValueError: return 1.0
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, p[idx]*(m-rank))); adj[idx] = run
    return adj
rows = []
for pre, rnd in [('flowstate', 'random_flowstate'), ('tirex2', 'random_tirex2')]:
    for metric, hib in [('lateauc_p1', True), ('dynerr', False)]:
        cells = []
        for fam in FAMS:
            for bud in BUDGETS:
                a = pu[(pu.family == fam) & (pu.kind == pre) & (pu.budget == bud)].set_index('unit')
                b = pu[(pu.family == fam) & (pu.kind == rnd) & (pu.budget == bud)].set_index('unit')
                common = sorted(set(a.index) & set(b.index))
                if len(common) < 2: continue
                d = (a.loc[common, metric].values-b.loc[common, metric].values) if hib else (b.loc[common, metric].values-a.loc[common, metric].values)
                cells.append(dict(pretrained=pre, random_ctrl=rnd, family=fam, budget=bud, metric=metric,
                                  n=len(common), mean_gain=float(d.mean()), p_wilcoxon=wilp(d),
                                  w=int((d > 1e-12).sum()), l=int((d < -1e-12).sum()), t=int((np.abs(d) <= 1e-12).sum()),
                                  fewshot=(bud != 'frac100')))
        adj = holm([c['p_wilcoxon'] for c in cells])
        for c, ap in zip(cells, adj):
            c['p_holm'] = float(ap); c['sig'] = bool(ap < .05); c['pretrain_better'] = bool(c['mean_gain'] > 0)
            rows.append(c)
my = pd.DataFrame(rows); my.to_csv(AUD/'e5b_holm_4fam_recomputed.csv', index=False)
arch = pd.read_csv(D/'e5b_clean_pretrain_ablation_holm.csv')
mg = arch.merge(my, on=['pretrained', 'random_ctrl', 'family', 'budget', 'metric'], suffixes=('_a', '_m'))
pdiff = float(np.max(np.abs(mg['p_holm_a']-mg['p_holm_m']))) if len(mg) else float('nan')
gdiff = float(np.max(np.abs(mg['mean_gain_a']-mg['mean_gain_m']))) if len(mg) else float('nan')
sigagree = bool((mg['sig_a'].astype(str) == mg['sig_m'].astype(str)).all()) if len(mg) else False
pbagree = bool((mg['pretrain_better_a'].astype(str) == mg['pretrain_better_m'].astype(str)).all()) if len(mg) else False
wlagree = bool((mg['w_a'] == mg['w_m']).all() and (mg['l_a'] == mg['l_m']).all()) if len(mg) else False
def sigtab(df, metric):
    s = df[(df.metric == metric) & (df.sig)]
    def sk(d): return {f'{k[0]}|{k[1]}': int(v) for k, v in d.items()}
    return dict(pretrain_better=sk(s[s.pretrain_better].groupby(['pretrained', 'family']).size().to_dict()),
                random_better=sk(s[~s.pretrain_better].groupby(['pretrained', 'family']).size().to_dict()),
                total_sig_by_backbone={k: int(v) for k, v in s.groupby('pretrained').size().to_dict().items()})
late = sigtab(my, 'lateauc_p1'); dyn = sigtab(my, 'dynerr')
# HPTLPT pretrain-better sig detail (w/l precision)
hpt = my[(my.family == 'HPTLPT') & (my.sig) & (my.pretrain_better) & (my.metric == 'lateauc_p1')]
hpt_detail = hpt[['pretrained', 'budget', 'mean_gain', 'p_holm', 'w', 'l', 't']].to_dict('records')
# SHA256 full
sp = D/'SHA256SUMS.txt'; nok = 0; bad = []; miss = []
for line in sp.read_text().splitlines():
    if not line.strip(): continue
    h, rel = line.split(None, 1); rel = rel.strip().lstrip('*'); f = D/rel
    if not f.exists(): miss.append(rel); continue
    hh = hashlib.sha256()
    with open(f, 'rb') as fh:
        for ch in iter(lambda: fh.read(1 << 20), b''): hh.update(ch)
    if hh.hexdigest() == h: nok += 1
    else: bad.append(rel)
REP = dict(n_recompute=n, worst_rel_by_metric=worst, n_mismatches=len(mism), mismatches=mism[:30], diverged=div,
           pca_dim_by_kind={k: sorted(v) for k, v in pca_meta.items()},
           holm=dict(n_arch=len(arch), n_my=len(my), n_merged=len(mg), max_p_holm_diff=pdiff, max_mean_gain_diff=gdiff,
                     sig_agree=sigagree, pretrain_better_agree=pbagree, wl_agree=wlagree,
                     family='per (pretrained,random_ctrl,metric) x 4 fams x 8 budgets = 32',
                     lateauc=late, dynerr=dyn, HPTLPT_pretrain_better_lateauc_detail=hpt_detail),
           sha256=dict(n_lines=len(sp.read_text().splitlines()), n_ok=nok, n_bad=len(bad), bad=bad[:15], n_missing=len(miss), missing=miss[:15]),
           total_e5_runs=len(glob.glob(str(D/'*_s*.unit.csv'))),
           random_init_verified='code-level (gate23 E5b): random_flowstate FlowStateModel(cfg) no pretrained seed456 pca8; random_tirex2 TiRexZero(hp) no state_dict seed456 pca32; HPTLPT cache dims identical to pretrained')
json.dump(REP, open(AUD/'e5b_hptlpt_audit.json', 'w'), indent=2, default=str)
log('Holm merged', len(mg), 'p_holm diff', pdiff, 'gain diff', gdiff, 'sig agree', sigagree, 'pb agree', pbagree, 'wl agree', wlagree)
log('lateauc sig pretrain-better:', late['pretrain_better'])
log('lateauc sig random-better:', late['random_better'])
log('lateauc total sig by backbone:', late['total_sig_by_backbone'])
log('dynerr sig pretrain-better:', dyn['pretrain_better'])
log('SHA256 lines', REP['sha256']['n_lines'], 'ok', nok, 'bad', len(bad), 'miss', len(miss), 'total_e5_runs', REP['total_e5_runs'])
print('E5B_HPTLPT_AUDIT_COMPLETE')