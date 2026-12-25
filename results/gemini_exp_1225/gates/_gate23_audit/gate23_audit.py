"""gate23_audit.py — Stage2/3 独立审计（auditor t14）。CPU-only。自实现指标，不 import src.eval。"""
from __future__ import annotations
import glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
AUD = OUT / '_gate23_audit'; AUD.mkdir(exist_ok=True)
sys.path.insert(0, str(OUT / 'code'))
RTOL, ATOL = 1e-6, 1e-9
T0 = time.time()
def log(*a): print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

# ---- 独立指标 ----
def my_auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0: return float('nan')
    r = stats.rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos)*(len(pos)+1)/2)/(len(neg)*len(pos)))
def my_tpr(neg, pos, alpha):
    n0 = len(neg)
    if n0 == 0 or len(pos) == 0: return float('nan')
    s = np.sort(neg); idx = min(n0-1, max(0, n0-int(np.floor(alpha*n0))-1))
    return float((pos > s[idx]).mean())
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
def my_unit_eval(fam, method, seed, res, info, dyn, secs, half_early, sb=None):
    va = info[:, 0] == 1; te = info[:, 0] == 2
    sc = my_scores(res, va, sb); thr = float(np.quantile(sc[va], 0.99, method='higher'))
    ae = np.abs(res).mean(axis=1); deg = info[:, 3] == 0; rows = []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); q = info[g]; a = deg[g]; h = ~a; d = dyn[g]
        v = sc[g]; ts = secs[g]; er = ae[g]
        e1 = a & (q[:, 4] < .1); l1 = a & (q[:, 4] >= .1); e2 = a & half_early[g]; l2 = a & ~half_early[g]
        bad = v > thr; ev = my_events(v, q[:, 2], thr)
        fh = float(ts[ev & a].min()/3600) if (ev & a).any() else float('nan')
        ft = int(bad[h].sum()); fd = int(bad[h & d].sum())
        row = dict(family=fam, method=method, seed=int(seed), unit=int(u),
            err=float(er[h].mean()) if h.any() else np.nan,
            dynerr=float(er[h & d].mean()) if (h & d).any() else np.nan,
            lowerr=float(er[h & ~d].mean()) if (h & ~d).any() else np.nan,
            auc_full=my_auc(v[h], v[a]), earlyauc_p1=my_auc(v[h], v[e1]), lateauc_p1=my_auc(v[h], v[l1]),
            earlyauc_p2=my_auc(v[h], v[e2]), lateauc_p2=my_auc(np.r_[v[h], v[e2]], v[l2]), dynauc=my_auc(v[h & d], v[a & d]),
            fpr=float(bad[h].mean()) if h.any() else np.nan, dynfpr=float(bad[h & d].mean()) if (h & d).any() else np.nan,
            dyn_fp_share=float(fd/ft) if ft > 0 else np.nan, dyn_win_share=float((h & d).sum()/h.sum()) if h.any() else np.nan,
            alarms_h=int(ev[h].sum()), fp100=float(ev[h].mean()*6000) if h.any() else np.nan,
            by10=int(np.isfinite(fh) and fh <= 10), by20=int(np.isfinite(fh) and fh <= 20),
            clean10=int(np.isfinite(fh) and fh <= 10 and ev[h].sum() == 0), hit=int(np.isfinite(fh)), hours=fh, thr=thr, healthy_n=int(h.sum()))
        for al in (.005, .01, .05, .10):
            tg = str(al*100).replace('.', 'p').rstrip('0').rstrip('p')
            row[f'tpr_early_p1_fpr{tg}'] = my_tpr(v[h], v[e1], al); row[f'tpr_late_p2_fpr{tg}'] = my_tpr(v[h], v[l2], al)
        rows.append(row)
    return pd.DataFrame(rows)

BUNDLES = {}
def bundle(fam):
    if fam not in BUNDLES:
        m = np.load(OUT/'prepared'/fam/'meta.npz', allow_pickle=True)
        ev = np.r_[m['va_idx'].astype(np.int64), m['te_idx'].astype(np.int64)]
        BUNDLES[fam] = dict(ev=ev, info=m['info'].astype(np.float64)[ev], dyn=m['dyn'].astype(bool)[ev],
                            secs=m['secs'].astype(np.float64)[ev], half_early=m['half_early'].astype(bool)[ev],
                            scale=m['scale'].astype(np.float64), res_sy=np.load(OUT/'prepared'/fam/'res_sy.npy'))
    return BUNDLES[fam]

def recompute_dir(d, label):
    files = sorted(glob.glob(str(d/'*_s*.unit.csv')))
    worst = {}; mism = []; n = 0; dfs = []
    for f in files:
        p = Path(f); tag = p.name[:-len('.unit.csv')]; fam, rest = tag.split('.', 1)
        method, ss = rest.rsplit('_s', 1); seed = int(ss)
        rp = d/f'{tag}.res.npy'
        if not rp.exists(): mism.append(dict(run=tag, issue='no res')); continue
        res = np.load(rp); sbp = d/f'{tag}.scale_b.npy'; sb = np.load(sbp) if sbp.exists() else None
        b = bundle(fam)
        if not np.isfinite(res).all(): mism.append(dict(run=tag, issue='nonfinite res'))
        mine = my_unit_eval(fam, method, seed, res, b['info'], b['dyn'], b['secs'], b['half_early'], sb)
        ref = pd.read_csv(p); dfs.append(ref)
        mg = ref.merge(mine, on=['family', 'method', 'seed', 'unit'], suffixes=('_r', '_m'))
        if len(mg) != len(ref): mism.append(dict(run=tag, issue=f'rows {len(ref)} vs {len(mg)}'))
        for c in mine.columns:
            if c in ('family', 'method', 'seed', 'unit') or c+'_r' not in mg.columns: continue
            a = mg[c+'_r'].to_numpy(float); bb = mg[c+'_m'].to_numpy(float)
            ok = np.isclose(a, bb, rtol=RTOL, atol=ATOL, equal_nan=True)
            rel = np.abs(a-bb)/np.maximum(np.abs(a), 1e-30); rel[~np.isfinite(a) & ~np.isfinite(bb)] = 0
            worst[c] = max(worst.get(c, 0.0), float(np.nanmax(rel)) if len(rel) else 0.0)
            if not ok.all(): mism.append(dict(run=tag, metric=c, n_bad=int((~ok).sum())))
        n += 1
    log(f'recompute {label}: {n} runs, mismatches={len(mism)}, worst dynerr={worst.get("dynerr",0):.2e} lateauc={worst.get("lateauc_p1",0):.2e} fp100={worst.get("fp100",0):.2e}')
    return dict(n_runs=n, worst=worst, n_mism=len(mism), mismatches=mism[:40]), pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

REP = {}
# ===== Part A: E3 / E5 / E7 recomputation =====
e3_rep, e3_ut = recompute_dir(OUT/'e3_graph', 'e3'); REP['e3_recompute'] = e3_rep
e5_rep, e5_ut = recompute_dir(OUT/'e5_tsfm_zoo', 'e5'); REP['e5_recompute'] = e5_rep
e7_rep, e7_ut = recompute_dir(OUT/'e7_distillation', 'e7'); REP['e7_recompute'] = e7_rep
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)

# ===== Part B: E5 coverage + independent Holm =====
e5_ut['kind'] = e5_ut.method.str.split('__').str[0]
e5_ut['budget'] = e5_ut.method.str.split('__').str[1]
cov = e5_ut.groupby(['family', 'kind', 'budget']).seed.nunique()
cov_missing = [f'{f}/{k}/{b}: seeds={int(s)}' for (f, k, b), s in cov.items() if s != 3]
kinds = sorted(e5_ut.kind.unique()); budgets = sorted(e5_ut.budget.unique()); fams4 = ['DS02', 'DS04', 'HPC', 'HPTLPT']
expect_cells = {(f, k, b) for f in fams4 for k in kinds for b in budgets}
have_cells = set(zip(e5_ut.family, e5_ut.kind, e5_ut.budget))
missing_cells = sorted(expect_cells - have_cells)
# unit-level seed means (independent, from recomputed-verified unit csv)
pu = e5_ut.groupby(['family', 'kind', 'budget', 'unit'], as_index=False).mean(numeric_only=True)
def wilcoxon_p(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0 or not np.any(d != 0): return 1.0
    try: return float(stats.wilcoxon(d, zero_method='wilcox').pvalue)
    except ValueError: return 1.0
def perm_p(d, n_perm=10000, seed=42):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; n = len(d)
    if n == 0: return 1.0
    obs = abs(d.mean())
    if obs == 0: return 1.0
    if n <= 15:
        signs = np.array([[1-2*((i >> j) & 1) for j in range(n)] for i in range(2**n)], float)
        pm = np.abs((signs*d).mean(axis=1))
        return float((pm >= obs-1e-15).mean())
    rng = np.random.default_rng(seed); signs = rng.choice([-1., 1.], size=(n_perm, n))
    pm = np.abs((signs*d).mean(axis=1))
    return float((np.sum(pm >= obs-1e-15)+1)/(n_perm+1))
def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, min(1.0, p[idx]*(m-rank))); adj[idx] = run
    return adj
BK8 = ['chronos2', 'flowstate', 'tirex2', 'moirai2', 'sundial', 'timesfm25', 'granite_ttm', 'moment']
rows = []
for bk in BK8:
    for metric, hib in [('lateauc_p1', True), ('dynerr', False)]:
        cellrows = []
        for fam in fams4:
            for btag in budgets:
                a = pu[(pu.family == fam) & (pu.kind == bk) & (pu.budget == btag)].set_index('unit')
                b = pu[(pu.family == fam) & (pu.kind == 'random_chronos2') & (pu.budget == btag)].set_index('unit')
                common = sorted(set(a.index) & set(b.index))
                if len(common) < 2: continue
                d = (a.loc[common, metric].values - b.loc[common, metric].values) if hib else (b.loc[common, metric].values - a.loc[common, metric].values)
                wp = wilcoxon_p(d); pp = perm_p(d)
                cellrows.append(dict(backbone=bk, family=fam, budget=btag, metric=metric, n=len(common),
                                     mean_gain=float(d.mean()), p_wilcoxon=wp, p_perm=pp,
                                     w=int((d > 1e-12).sum()), l=int((d < -1e-12).sum()),
                                     fewshot=(btag != 'frac100')))
        if cellrows:
            adj = holm([r['p_wilcoxon'] for r in cellrows])
            for r, ap in zip(cellrows, adj):
                r['p_holm'] = float(ap); r['sig'] = bool(ap < .05); r['pretrain_better'] = bool(r['mean_gain'] > 0)
                rows.append(r)
myhol = pd.DataFrame(rows)
myhol.to_csv(AUD/'e5_holm_recomputed.csv', index=False)
# compare to archived
arch = pd.read_csv(OUT/'e5_tsfm_zoo'/'e5_zoo_holm_all.csv')
mg = arch.merge(myhol, on=['backbone', 'family', 'budget', 'metric'], suffixes=('_a', '_m'))
pdiff = float(np.max(np.abs(mg['p_holm_a'] - mg['p_holm_m']))) if len(mg) else float('nan')
sig_agree = bool((mg['sig_a'].astype(str) == mg['sig_m'].astype(str)).all()) if len(mg) else False
# significant pretrain-better counts (lateauc), few-shot vs all
def cnt(df, metric, fewshot_only):
    s = df[(df.metric == metric) & (df.sig) & (df.pretrain_better)]
    if fewshot_only: s = s[s.fewshot]
    return s.groupby('backbone').size().to_dict()
REP['e5_holm'] = dict(n_arch_rows=len(arch), n_my_rows=len(myhol), n_merged=len(mg),
                      max_p_holm_abs_diff=pdiff, sig_all_agree=sig_agree,
                      holm_family='per (backbone,metric) across 4 fams x 8 budgets = 32 tests',
                      sig_pretrain_better_lateauc_ALL=cnt(myhol, 'lateauc_p1', False),
                      sig_pretrain_better_lateauc_FEWSHOT=cnt(myhol, 'lateauc_p1', True),
                      sig_pretrain_better_dynerr_ALL=cnt(myhol, 'dynerr', False),
                      sig_pretrain_better_dynerr_FEWSHOT=cnt(myhol, 'dynerr', True),
                      coverage_missing_seeds=cov_missing, missing_cells=missing_cells,
                      n_kinds=len(kinds), kinds=kinds, budgets=budgets,
                      random_control_only='random_chronos2 (no random_flowstate/tirex2/etc)',
                      pca_dim_confound='flowstate pca8/L128 vs others pca32; tsfm_token_dim=pca_k per backbone')
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)
log('E5 Holm: merged', len(mg), 'max p_holm diff', pdiff, 'sig agree', sig_agree)
log('E5 sig pretrain-better lateauc FEWSHOT:', REP['e5_holm']['sig_pretrain_better_lateauc_FEWSHOT'])

# ===== Part C: E3 DAG mask structural audit (independent build) =====
from src.data.schema import build_gaspath_dag_mask, get_node_names, PROXY_GROUPS_STATIC, STATION_MAP, XS_NAMES
dag_rep = {}
E3_FAMS = ['DS02', 'DS04', 'DS08a', 'DS08c', 'HPC', 'HPT', 'HPTLPT', 'LPCHPC', 'ALL']
for fam in E3_FAMS:
    nodes = get_node_names(fam); stations = np.array([STATION_MAP[n] for n in nodes])
    allow, dist = build_gaspath_dag_mask(fam, mode='strict_dag')
    # downstream->upstream must be False: dst(row) attends src(col); forbid src_station > dst_station
    bad_dir = int(((stations[None, :] > stations[:, None]) & allow).sum())
    # proxy mutual block within sensor rows
    n2i = {n: i for i, n in enumerate(nodes)}
    proxy_viol = 0
    for grp in PROXY_GROUPS_STATIC:
        idxs = [n2i[g] for g in grp if g in n2i]
        for a in idxs:
            for b in idxs:
                if allow[a, b]: proxy_viol += 1
    # no X_v/T nodes
    forbidden = [n for n in nodes if n in ('hs', 'elapsed', 'RUL', 'T') or n.startswith('Sm')]
    # random matched density
    arand, _ = build_gaspath_dag_mask(fam, mode='random_matched', rng_seed=42)
    dens_strict = int(allow[4:].sum(axis=1).mean()); dens_rand = int(arand[4:].sum(axis=1).mean())
    dag_rep[fam] = dict(downstream_to_upstream_edges=bad_dir, proxy_mutual_violations=proxy_viol,
                        forbidden_nodes=forbidden, n_nodes=len(nodes),
                        strict_avg_indeg=dens_strict, random_avg_indeg=dens_rand)
REP['e3_dag'] = dag_rep
# localization aggregation consistency
loc_files = sorted(glob.glob(str(OUT/'e3_graph'/'*.loc.json')))
loc_rows = [json.load(open(f)) for f in loc_files]
loc_df = pd.DataFrame(loc_rows)
loc_agg = loc_df.groupby(['family', 'method'])[['top1', 'top3']].mean().reset_index()
loc_arch = pd.read_csv(OUT/'e3_graph'/'e3_localization.csv')
lmg = loc_arch.merge(loc_agg, on=['family', 'method'], suffixes=('_a', '_m'))
loc_diff = float(np.max(np.abs(lmg['top1_a'] - lmg['top1_m']))) if len(lmg) else float('nan')
REP['e3_loc'] = dict(n_loc_json=len(loc_files), n_arch_rows=len(loc_arch), max_top1_agg_diff=loc_diff,
                     top1_by_method=loc_df.groupby('method').top1.mean().round(4).to_dict(),
                     top3_by_method=loc_df.groupby('method').top3.mean().round(4).to_dict(),
                     note='E3 archives no .pt weights; localization recomputed from loc.json aggregation only; T_eval read only at eval')
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)
log('E3 DAG audit done; loc json', len(loc_files), 'top1 agg diff', loc_diff)

# ===== Part D: E7 student/teacher ratio + latency archive =====
e2sum = pd.read_csv(OUT/'e2_slow_fast'/'e2_summary.csv')
e7sum = pd.read_csv(OUT/'e7_distillation'/'e7_summary.csv')
ratio = {}
for fam in fams4:
    t = float(e2sum[(e2sum.family == fam) & (e2sum.method == 'B5_flagship_BAD_chronos2')].dynerr.iloc[0])
    nk = float(e7sum[(e7sum.family == fam) & (e7sum.method == 'student_no_kd_f100')].dynerr.iloc[0])
    kd = float(e7sum[(e7sum.family == fam) & (e7sum.method == 'student_with_kd_f100')].dynerr.iloc[0])
    ratio[fam] = dict(teacher_B5=t, student_no_kd=nk, student_with_kd=kd,
                      ratio_no_kd=nk/t, ratio_with_kd=kd/t, kd_helps=bool(kd < nk),
                      le_1_03_kd=bool(kd/t <= 1.03), le_1_03_nk=bool(nk/t <= 1.03))
lat = pd.read_csv(OUT/'e7_distillation'/'e7_latency_benchmark.csv')
lat_ratio = {}
for fam in fams4:
    th = float(lat[(lat.family == fam) & (lat.role == 'teacher_head_only')].per_window_ms.iloc[0])
    st = float(lat[(lat.family == fam) & (lat.role == 'student_ssm')].per_window_ms.iloc[0])
    lat_ratio[fam] = dict(teacher_head_ms=th, student_ms=st, head_only_speedup=th/st)
REP['e7'] = dict(ratio=ratio, latency_head_only=lat_ratio,
                 latency_gap='benchmark excludes 119M TSFM encoder (teacher_head_only 66801 params); >=10x NOT demonstrated by archive; full-teacher CPU benchmark in e7_bench.json',
                 seeds=[42, 123, 789], n_seeds=3, fewshot_distillation='NOT run (only f100 full-data)',
                 kd_helps_count=sum(1 for f in fams4 if ratio[f]['kd_helps']))
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)
log('E7 ratios:', {f: round(ratio[f]['ratio_with_kd'], 3) for f in fams4})

# ===== Part E: SHA256 + divergence + coverage + age controls =====
sha = {}; div = {}; agecov = {}
for label, d in [('e3', OUT/'e3_graph'), ('e5', OUT/'e5_tsfm_zoo'), ('e6', OUT/'e6_icl_transfer'), ('e7', OUT/'e7_distillation')]:
    sp = d/'SHA256SUMS.txt'
    if sp.exists():
        nok = 0; bad = []; miss = []
        for line in sp.read_text().splitlines():
            if not line.strip(): continue
            h, rel = line.split(None, 1); rel = rel.strip().lstrip('*'); f = d/rel
            if not f.exists(): miss.append(rel); continue
            hh = hashlib.sha256()
            with open(f, 'rb') as fh:
                for ch in iter(lambda: fh.read(1 << 20), b''): hh.update(ch)
            if hh.hexdigest() == h: nok += 1
            else: bad.append(rel)
        sha[label] = dict(n_ok=nok, n_bad=len(bad), bad=bad[:10], n_missing=len(miss), missing=miss[:10])
    pts = sorted(glob.glob(str(d/'*_s*.pt')))
    nd = 0; dl = []
    for pt in pts:
        try:
            m = torch.load(pt, map_location='cpu', weights_only=False).get('meta', {})
            if m.get('diverged', False): nd += 1; dl.append(Path(pt).name)
        except Exception as e:
            dl.append(f'{Path(pt).name}:ERR')
    div[label] = dict(n_pt=len(pts), n_diverged=nd, diverged=dl[:10])
    # age controls presence in units csv
    uf = d/f'{label}_units.csv'
    if uf.exists():
        cols = pd.read_csv(uf, nrows=1).columns.tolist()
        agecov[label] = dict(has_time_only='time_only_early_auc' in cols,
                             has_age_spearman='healthy_score_age_spearman' in cols,
                             has_partial='early_partial_spearman_given_age' in cols,
                             has_flight_only='flight_only_early_auc' in cols)
REP['sha256'] = sha; REP['divergence'] = div; REP['age_controls_coverage'] = agecov
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)
log('SHA256:', {k: (v.get('n_ok'), v.get('n_bad'), v.get('n_missing')) for k, v in sha.items()})
log('divergence:', {k: (v['n_pt'], v['n_diverged']) for k, v in div.items()})
log('age coverage:', agecov)

# ===== Part F: E6 internal consistency + u14 =====
e6u = pd.read_csv(OUT/'e6_icl_transfer'/'e6_units.csv')
e6s = pd.read_csv(OUT/'e6_icl_transfer'/'e6_summary.csv')
pu6 = e6u.groupby(['family', 'method', 'unit'], as_index=False).mean(numeric_only=True)
agg6 = pu6.drop(columns=['unit', 'seed'], errors='ignore').groupby(['family', 'method'], as_index=False).mean(numeric_only=True)
mg6 = e6s.merge(agg6, on=['family', 'method'], suffixes=('_a', '_m'))
w6 = {}
for c in agg6.columns:
    if c in ('family', 'method') or c+'_a' not in mg6.columns: continue
    a = mg6[c+'_a'].to_numpy(float); b = mg6[c+'_m'].to_numpy(float)
    ok = np.isclose(a, b, rtol=RTOL, atol=ATOL, equal_nan=True)
    w6[c] = bool(ok.all())
# arm means across targets
arm_means = e6s.groupby('method')[['dynerr', 'lateauc_p1', 'fp100', 'by10', 'clean10']].mean().round(4).to_dict('index')
# u14 individual zero-bias: per-unit dynerr/lateauc for unit 14 across arms (targets that have unit14)
u14 = e6u[e6u.unit == 14].groupby(['family', 'method'])[['dynerr', 'lateauc_p1', 'fp100']].mean().round(4).reset_index()
REP['e6'] = dict(summary_eq_agg_units=all(w6.values()), per_metric_ok=w6,
                 n_unit_rows=len(e6u), n_targets=e6u.family.nunique(), n_arms=e6u.method.nunique(),
                 arm_means=arm_means, u14_rows=u14.to_dict('records'),
                 no_residual_npy=True, no_age_controls=True,
                 note='E6 evaluation-only; no res.npy archived -> recomputation via CPU re-run (e6_rerun.json); age controls absent in archive')
json.dump(REP, open(AUD/'recompute_report.json', 'w'), indent=2)
log('E6 summary==agg:', all(w6.values()), 'arms:', list(arm_means.keys()))
print('MAIN_AUDIT_COMPLETE')