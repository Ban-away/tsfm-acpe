"""gate1_audit.py — Stage1 门控独立审计（auditor, t6）。CPU-only。
独立复算全部 E0/E1/E2/E4 残差指标（自实现公式，不 import src.eval），
SHA256 核验、发散核查、E1 稳态实测、E4 趋势复算、机龄负对照补齐、
机组级配对统计（Wilcoxon+置换+Bootstrap+Holm）、X_v 泄漏诊断。
输出: /root/autodl-tmp/gemini_exp_1225/_gate1_audit/*.json|csv
"""
from __future__ import annotations
import glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats

OUT = Path('/root/autodl-tmp/gemini_exp_1225')
AUD = OUT / '_gate1_audit'
AUD.mkdir(exist_ok=True)
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
SEEDS = [42, 123, 789]
RTOL, ATOL = 1e-6, 1e-9
EXP_DIRS = {'e0': OUT / 'e0_baselines', 'e1': OUT / 'e1_attention_physics',
            'e2': OUT / 'e2_slow_fast', 'e4': OUT / 'e4_hetero_trend'}
T0 = time.time()

def log(*a):
    print(f'[{time.time()-T0:7.1f}s]', *a, flush=True)

# ---------------- 独立指标实现（不依赖 src.eval） ----------------
def my_auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0:
        return float('nan')
    r = stats.rankdata(np.concatenate([neg, pos]))
    rp = r[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2.0) / (len(neg) * len(pos)))

def my_tpr_cap(neg, pos, alpha):
    n0 = len(neg)
    if n0 == 0 or len(pos) == 0:
        return float('nan')
    s = np.sort(neg)
    idx = min(n0 - 1, max(0, n0 - int(np.floor(alpha * n0)) - 1))
    return float((pos > s[idx]).mean())

def my_scores(res, va_mask, sb=None):
    e = np.asarray(res, dtype=np.float64)
    if sb is not None:
        e = e / np.maximum(np.asarray(sb, dtype=np.float64), 1e-4)
    med = np.median(e[va_mask], axis=0)
    a = e - med
    mad = np.maximum(np.median(np.abs(a[va_mask]), axis=0), 1e-7)
    return np.abs(a / mad).max(axis=1)

def my_events(v, cyc, thr, k=3):
    """同航班连续k点越限上升沿（向量化实现）。"""
    bad = v > thr
    n = len(bad)
    act = np.zeros(n, dtype=bool)
    if n >= k:
        ok = np.ones(n - k + 1, dtype=bool)
        for j in range(k):
            ok &= bad[j:j + n - k + 1]
        ok &= (cyc[k - 1:] == cyc[:n - k + 1])
        act[k - 1:] = ok
    return act & ~np.r_[False, act[:-1]]

def my_unit_eval(fam, method, seed, res, info, dyn, secs, half_early, sb=None):
    va = info[:, 0] == 1
    te = info[:, 0] == 2
    sc = my_scores(res, va, sb)
    thr = float(np.quantile(sc[va], 0.99, method='higher'))
    abs_err = np.abs(res).mean(axis=1)
    deg = info[:, 3] == 0
    rows = []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u))
        q = info[g]; a = deg[g]; h = ~a; d = dyn[g]
        v = sc[g]; ts = secs[g]; er = abs_err[g]
        e1 = a & (q[:, 4] < 0.10); l1 = a & (q[:, 4] >= 0.10)
        e2 = a & half_early[g]; l2 = a & (~half_early[g])
        bad = v > thr
        ev = my_events(v, q[:, 2], thr, 3)
        fh = float(ts[ev & a].min() / 3600.0) if (ev & a).any() else float('nan')
        fp_tot = int(bad[h].sum()); fp_dyn = int(bad[h & d].sum())
        row = dict(family=fam, method=method, seed=int(seed), unit=int(u),
            err=float(er[h].mean()) if h.any() else np.nan,
            dynerr=float(er[h & d].mean()) if (h & d).any() else np.nan,
            lowerr=float(er[h & ~d].mean()) if (h & ~d).any() else np.nan,
            auc_full=my_auc(v[h], v[a]), earlyauc_p1=my_auc(v[h], v[e1]),
            lateauc_p1=my_auc(v[h], v[l1]), earlyauc_p2=my_auc(v[h], v[e2]),
            lateauc_p2=my_auc(np.r_[v[h], v[e2]], v[l2]),
            dynauc=my_auc(v[h & d], v[a & d]),
            fpr=float(bad[h].mean()) if h.any() else np.nan,
            dynfpr=float(bad[h & d].mean()) if (h & d).any() else np.nan,
            dyn_fp_share=float(fp_dyn / fp_tot) if fp_tot > 0 else np.nan,
            dyn_win_share=float((h & d).sum() / h.sum()) if h.any() else np.nan,
            alarms_h=int(ev[h].sum()),
            fp100=float(ev[h].mean() * 6000.0) if h.any() else np.nan,
            by10=int(np.isfinite(fh) and fh <= 10.0),
            by20=int(np.isfinite(fh) and fh <= 20.0),
            clean10=int(np.isfinite(fh) and fh <= 10.0 and ev[h].sum() == 0),
            hit=int(np.isfinite(fh)), hours=fh, thr=thr, healthy_n=int(h.sum()))
        for alpha in (0.005, 0.01, 0.05, 0.10):
            tag = str(alpha * 100.0).replace('.', 'p').rstrip('0').rstrip('p')
            row[f'tpr_early_p1_fpr{tag}'] = my_tpr_cap(v[h], v[e1], alpha)
            row[f'tpr_late_p2_fpr{tag}'] = my_tpr_cap(v[h], v[l2], alpha)
        rows.append(row)
    return pd.DataFrame(rows), sc

# ---------------- 机龄负对照（独立实现） ----------------
def my_age_controls(scores, info, early_cut=0.10):
    te = info[:, 0] == 2
    deg = info[:, 3] == 0
    cum = np.zeros(len(info))
    ta, fa, hc, ep = [], [], [], []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u))
        g = g[np.lexsort((info[g, 5], info[g, 2]))]
        cum[g] = np.arange(len(g)) * 60.0 / 3600.0
        cyc = info[g, 2]; a = deg[g]; h = ~a
        early = a & (info[g, 4] < early_cut)
        if h.any() and early.any():
            ta.append(my_auc(cum[g][h], cum[g][early]))
            fa.append(my_auc(cyc[h].astype(float), cyc[early].astype(float)))
            if np.std(scores[g][h]) > 1e-12 and np.std(cum[g][h]) > 1e-12:
                hc.append(float(stats.spearmanr(scores[g][h], cum[g][h]).statistic))
            sel = h | early
            cov = np.column_stack([cum[g][sel], cum[g][sel] ** 2, cyc[sel], cyc[sel] ** 2])
            x = scores[g][sel]; y = a[sel].astype(float)
            rx = stats.rankdata(x); ry = stats.rankdata(y)
            rc = np.column_stack([np.ones(len(x)), *[stats.rankdata(cov[:, j]) for j in range(4)]])
            bx = np.linalg.lstsq(rc, rx, rcond=None)[0]
            by = np.linalg.lstsq(rc, ry, rcond=None)[0]
            ex = rx - rc @ bx; ey = ry - rc @ by
            if np.std(ex) >= 1e-12 and np.std(ey) >= 1e-12:
                ep.append(float(stats.pearsonr(ex, ey).statistic))
    # 双约束受控配对（同cycle、异机组、累计小时差<=2h）
    h_idx = np.flatnonzero(te & ~deg)
    e_idx = np.flatnonzero(te & deg & (info[:, 4] < early_cut))
    pairs = 0
    for c in np.intersect1d(np.unique(info[h_idx, 2]), np.unique(info[e_idx, 2])):
        hcc = h_idx[info[h_idx, 2] == c]; ecc = e_idx[info[e_idx, 2] == c]
        for ei in ecc:
            pairs += int(((info[hcc, 1] != info[ei, 1]) & (np.abs(cum[hcc] - cum[ei]) <= 2.0)).sum())
    return dict(time_only_early_auc=float(np.nanmean(ta)) if ta else np.nan,
                flight_only_early_auc=float(np.nanmean(fa)) if fa else np.nan,
                healthy_score_age_spearman=float(np.nanmean(hc)) if hc else np.nan,
                early_partial_spearman_given_age=float(np.nanmean(ep)) if ep else np.nan,
                dual_matched_pair_count=int(pairs))

# ---------------- 数据加载 ----------------
BUNDLES = {}
for fam in FAMS:
    m = np.load(OUT / 'prepared' / fam / 'meta.npz', allow_pickle=True)
    ev = np.r_[m['va_idx'].astype(np.int64), m['te_idx'].astype(np.int64)]
    BUNDLES[fam] = dict(ev=ev, info=m['info'].astype(np.float64)[ev],
                        dyn=m['dyn'].astype(bool)[ev], secs=m['secs'].astype(np.float64)[ev],
                        half_early=m['half_early'].astype(bool)[ev],
                        cdyn_dim=int(np.load(OUT / 'prepared' / fam / 'C_dyn.npy', mmap_mode='r').shape[1]))
log('bundles loaded', {f: len(b['ev']) for f, b in BUNDLES.items()})

# ---------------- Part 1: 全量独立复算 + 机龄负对照 ----------------
METRIC_COLS = None
recompute = {}
age_rows = []
unit_tables = {}
for exp, d in EXP_DIRS.items():
    files = sorted(glob.glob(str(d / '*_s*.unit.csv')))
    worst = {}
    mismatches = []
    n_checked = 0
    dfs = []
    for f in files:
        p = Path(f)
        tag = p.name[:-len('.unit.csv')]
        fam, rest = tag.split('.', 1)
        method, seed_s = rest.rsplit('_s', 1)
        seed = int(seed_s)
        rp = d / f'{tag}.res.npy'
        sbp = d / f'{tag}.scale_b.npy'
        if not rp.exists():
            mismatches.append(dict(run=tag, issue='res.npy missing'))
            continue
        res = np.load(rp)
        sb = np.load(sbp) if sbp.exists() else None
        b = BUNDLES[fam]
        mine, sc = my_unit_eval(fam, method, seed, res, b['info'], b['dyn'], b['secs'], b['half_early'], sb)
        ref = pd.read_csv(p)
        dfs.append(ref)
        key = ['family', 'method', 'seed', 'unit']
        mg = ref.merge(mine, on=key, suffixes=('_ref', '_my'))
        if len(mg) != len(ref):
            mismatches.append(dict(run=tag, issue=f'unit row mismatch {len(ref)} vs {len(mg)}'))
        for c in mine.columns:
            if c in key or c + '_ref' not in mg.columns:
                continue
            a = mg[c + '_ref'].to_numpy(dtype=float); bb = mg[c + '_my'].to_numpy(dtype=float)
            ok = np.isclose(a, bb, rtol=RTOL, atol=ATOL, equal_nan=True)
            denom = np.maximum(np.abs(a), 1e-30)
            rel = np.abs(a - bb) / denom
            rel[~np.isfinite(a) & ~np.isfinite(bb)] = 0.0
            w = float(np.nanmax(rel)) if len(rel) else 0.0
            worst[c] = max(worst.get(c, 0.0), w)
            if not ok.all():
                bad = mg.loc[~ok, key].to_dict('records')
                mismatches.append(dict(run=tag, metric=c, n_bad=int((~ok).sum()), examples=bad[:3]))
        # 机龄负对照（独立重算，含 flight-only 与受控配对）
        ac = my_age_controls(sc, b['info'])
        age_rows.append(dict(exp=exp, family=fam, method=method, seed=seed, **ac))
        # 与 unit.csv 广播的3列对照
        for c in ('healthy_score_age_spearman', 'early_partial_spearman_given_age', 'time_only_early_auc'):
            if c in ref.columns:
                rv = float(ref[c].iloc[0])
                if not np.isclose(rv, ac[c], rtol=RTOL, atol=1e-7, equal_nan=True):
                    mismatches.append(dict(run=tag, metric='age_' + c, ref=rv, my=ac[c]))
        n_checked += 1
    recompute[exp] = dict(n_runs=n_checked, worst_rel_diff_by_metric=worst,
                          n_mismatches=len(mismatches), mismatches=mismatches[:50])
    unit_tables[exp] = pd.concat(dfs, ignore_index=True)
    log(f'recompute {exp}: {n_checked} runs, mismatches={len(mismatches)}, '
        f'worst dynerr={worst.get("dynerr", 0):.2e} lateauc_p1={worst.get("lateauc_p1", 0):.2e} '
        f'fp100={worst.get("fp100", 0):.2e} clean10={worst.get("clean10", 0):.2e}')

json.dump(recompute, open(AUD / 'recompute_report.json', 'w'), indent=2)
pd.DataFrame(age_rows).to_csv(AUD / 'age_controls_full.csv', index=False)

# 汇总级复算对照（seed→unit→family 两级等权）
summary_check = {}
for exp, d in EXP_DIRS.items():
    sp = d / f'{exp}_summary.csv'
    if not sp.exists():
        continue
    ref = pd.read_csv(sp)
    ut = unit_tables[exp]
    per_unit = ut.groupby(['family', 'method', 'unit'], as_index=False).mean(numeric_only=True)
    agg = per_unit.drop(columns=['unit', 'seed'], errors='ignore').groupby(['family', 'method'], as_index=False).mean(numeric_only=True)
    mg = ref.merge(agg, on=['family', 'method'], suffixes=('_ref', '_my'))
    w = {}
    for c in agg.columns:
        if c in ('family', 'method') or c + '_ref' not in mg.columns:
            continue
        a = mg[c + '_ref'].to_numpy(float); bb = mg[c + '_my'].to_numpy(float)
        ok = np.isclose(a, bb, rtol=RTOL, atol=ATOL, equal_nan=True)
        rel = np.abs(a - bb) / np.maximum(np.abs(a), 1e-30)
        rel[~np.isfinite(a) & ~np.isfinite(bb)] = 0.0
        w[c] = dict(worst_rel=float(np.nanmax(rel)) if len(rel) else 0.0, all_ok=bool(ok.all()))
    summary_check[exp] = w
json.dump(summary_check, open(AUD / 'summary_recompute_check.json', 'w'), indent=2)
log('summary-level recompute done')

# ---------------- Part 2: 清点 + 发散 + SHA256 ----------------
inv = {}
for exp, d in EXP_DIRS.items():
    pts = sorted(glob.glob(str(d / '*_s*.pt')))
    div = []
    metas = []
    for pt in pts:
        try:
            ck = torch.load(pt, map_location='cpu', weights_only=False)
            m = ck.get('meta', {})
            metas.append(dict(run=Path(pt).name[:-3], diverged=bool(m.get('diverged', False)),
                              best_epoch=m.get('best_epoch'), n_params=m.get('n_params')))
            if m.get('diverged', False):
                div.append(Path(pt).name)
        except Exception as e:
            div.append(f'{Path(pt).name}: LOAD_ERROR {e}')
    n_unit = len(glob.glob(str(d / '*_s*.unit.csv')))
    n_res = len(glob.glob(str(d / '*_s*.res.npy')))
    inv[exp] = dict(n_unit_csv=n_unit, n_res=n_res, n_pt=len(pts), n_diverged=len(div), diverged=div)
    pd.DataFrame(metas).to_csv(AUD / f'{exp}_run_meta.csv', index=False)
json.dump(inv, open(AUD / 'inventory_divergence.json', 'w'), indent=2)
log('inventory/divergence:', {k: (v['n_unit_csv'], v['n_pt'], v['n_diverged']) for k, v in inv.items()})

sha_report = {}
for exp, d in EXP_DIRS.items():
    sp = d / 'SHA256SUMS.txt'
    if not sp.exists():
        sha_report[exp] = dict(exists=False)
        continue
    n_ok, bad, missing = 0, [], []
    for line in sp.read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(None, 1)
        rel = rel.strip().lstrip('*')
        f = d / rel
        if not f.exists():
            missing.append(rel)
            continue
        hh = hashlib.sha256()
        with open(f, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                hh.update(chunk)
        if hh.hexdigest() == h:
            n_ok += 1
        else:
            bad.append(rel)
    sha_report[exp] = dict(exists=True, n_ok=n_ok, n_bad=len(bad), bad=bad[:20], n_missing=len(missing), missing=missing[:20])
json.dump(sha_report, open(AUD / 'sha256_verify.json', 'w'), indent=2)
log('sha256:', {k: (v.get('n_ok'), v.get('n_bad'), v.get('n_missing')) for k, v in sha_report.items()})

# ---------------- Part 3: E1 稳态零点实测（<1e-6 门控） ----------------
sys.path.insert(0, str(OUT / 'code'))
from src.models.attention_physics import PhysicsCrossAttentionHead  # noqa: E402
ARMS = {
    'A5_full_phys': dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=True),
    'A6_full_noTSFM': dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=True, use_tsfm=False),
}
steady = []
for fam in FAMS:
    tok = np.load(OUT / 'cache' / fam / 'chronos2.tokens.npy', mmap_mode='r')
    L, dtok = tok.shape[2], tok.shape[3]
    cd = BUNDLES[fam]['cdyn_dim']
    for arm, cfg in ARMS.items():
        for seed in SEEDS:
            pt = EXP_DIRS['e1'] / f'{fam}.{arm}_s{seed}.pt'
            if not pt.exists():
                steady.append(dict(family=fam, arm=arm, seed=seed, missing=True))
                continue
            w = torch.load(pt, map_location='cpu', weights_only=False)['weights']
            model = PhysicsCrossAttentionHead(in_tsfm_dim=dtok, d_model=128, n_heads=4, cdyn_dim=cd, **cfg)
            model.load_state_dict(w)
            model.eval()
            with torch.no_grad():
                vals = []
                for bs in (1, 4, 16):
                    z, _ = model(torch.zeros(bs, 8, 64), torch.zeros(bs, cd), torch.zeros(bs, 4, L, dtok))
                    vals.append(float(z.abs().max().item()))
            steady.append(dict(family=fam, arm=arm, seed=seed, max_abs_out=max(vals),
                               pass_1e6=bool(max(vals) < 1e-6), pass_1e5=bool(max(vals) < 1e-5)))
json.dump(steady, open(AUD / 'steady_state.json', 'w'), indent=2)
log('steady-state: n=', len(steady), 'max=', max(s.get('max_abs_out', 0) for s in steady),
    'all<1e-6:', all(s.get('pass_1e6', False) for s in steady))

# ---------------- Part 4: E4 趋势独立复算（DS02/HPC D1 s42 全套件） ----------------
def order_groups(info, mask):
    gs = []
    idx = np.flatnonzero(mask)
    for u in np.unique(info[idx, 1]):
        m = idx[info[idx, 1] == u]
        gs.append(m[np.lexsort((info[m, 5], info[m, 2]))])
    return gs

def my_detectors(scores, info, va):
    dets = [('inst', scores.copy())]
    groups = [g for part in (0, 1, 2) for g in order_groups(info, info[:, 0] == part)]
    for w in (0, 60, 180, 600):
        out = np.zeros_like(scores, dtype=np.float64)
        for g in groups:
            s = scores[g].astype(np.float64)
            cs = np.cumsum(s)
            if w <= 0:
                out[g] = cs / np.arange(1, len(s) + 1)
            else:
                lo = np.maximum(0, np.arange(len(s)) - w + 1)
                prev = np.r_[0.0, cs[:-1]]
                out[g] = (cs - prev[lo]) / (np.arange(len(s)) - lo + 1)
        dets.append((f'cma{w}', out))
    for lam in (0.02, 0.05, 0.10, 0.20):
        out = np.zeros_like(scores, dtype=np.float64)
        for g in groups:
            s = scores[g].astype(np.float64)
            e = np.empty_like(s); e[0] = s[0]
            for i in range(1, len(s)):
                e[i] = lam * s[i] + (1 - lam) * e[i - 1]
            out[g] = e
        dets.append((f'ewma{lam}', out))
    mu = float(np.median(scores[va]))
    sd = float(max(np.median(np.abs(scores[va] - mu)) * 1.4826, 1e-6))
    for kap in (0.5, 1.0, 1.5):
        kref = mu + kap * sd
        out = np.zeros_like(scores, dtype=np.float64)
        for g in groups:
            s = scores[g].astype(np.float64)
            v = 0.0; st = np.empty_like(s)
            for i in range(len(s)):
                v = max(0.0, v + s[i] - kref)
                st[i] = v
            out[g] = st
        dets.append((f'cusum{kap}', out))
    return dets

def my_calibrate(tsc, info, va, budget, k=3):
    vs = tsc[va]
    qs = np.linspace(0.90, 0.9999, 200)
    cands = np.unique(np.quantile(vs, qs, method='higher'))
    groups = order_groups(info, va)
    tot = max(int(va.sum()), 1)
    for thr in cands:
        ev = 0
        for g in groups:
            ev += int(my_events(tsc[g], info[g, 2], thr, k).sum())
        if ev / tot * 6000.0 <= budget:
            return float(thr)
    return float(np.quantile(vs, 0.999, method='higher'))

trend_ref = pd.read_csv(EXP_DIRS['e4'] / 'e4_trend_units.csv')
trend_check = []
for fam in ('DS02', 'HPC'):
    vname, seed = 'D1_hetero_only', 42
    tag = f'{fam}.{vname}_s{seed}'
    res = np.load(EXP_DIRS['e4'] / f'{tag}.res.npy')
    sb = np.load(EXP_DIRS['e4'] / f'{tag}.scale_b.npy')
    b = BUNDLES[fam]
    info = b['info']; va = info[:, 0] == 1; te = info[:, 0] == 2
    sc = my_scores(res, va, sb)
    for dname, tsc in my_detectors(sc, info, va):
        for bgt in (0.5, 1.0, 2.0):
            thr = my_calibrate(tsc, info, va, bgt)
            mname = f'{vname}__{dname}__b{bgt}'
            ref = trend_ref[(trend_ref.family == fam) & (trend_ref.method == mname) & (trend_ref.seed == seed)]
            for u in np.unique(info[te, 1]):
                g = np.flatnonzero(te & (info[:, 1] == u))
                a = info[g, 3] == 0; h = ~a
                ev = my_events(tsc[g], info[g, 2], thr, 3)
                fh = float(b['secs'][g][ev & a].min() / 3600.0) if (ev & a).any() else float('nan')
                nh = int(ev[h].sum())
                mine = dict(thr=thr, alarms_h=nh,
                            fp100=float(ev[h].mean() * 6000.0) if h.any() else np.nan,
                            by10=int(np.isfinite(fh) and fh <= 10.0),
                            clean10=int(np.isfinite(fh) and fh <= 10.0 and nh == 0), hours=fh)
                rr = ref[ref.unit == u]
                if len(rr) != 1:
                    trend_check.append(dict(family=fam, method=mname, unit=int(u), issue='ref row missing'))
                    continue
                for c, mv in mine.items():
                    rv = float(rr.iloc[0][c])
                    if not np.isclose(rv, mv, rtol=RTOL, atol=ATOL, equal_nan=True):
                        trend_check.append(dict(family=fam, method=mname, unit=int(u), metric=c, ref=rv, my=mv))
json.dump(dict(n_cases=2, n_mismatches=len(trend_check), mismatches=trend_check[:50]),
          open(AUD / 'trend_recompute.json', 'w'), indent=2)
log('trend recompute mismatches:', len(trend_check))

# ---------------- Part 5: 机组级配对统计 ----------------
def unit_means(exp, method):
    ut = unit_tables[exp]
    sub = ut[ut.method == method]
    return sub.groupby(['family', 'unit'], as_index=False).mean(numeric_only=True)

def paired_test(d, rng, n_perm=20000, n_boot=20000):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return dict(n=0)
    obs = float(d.mean())
    try:
        wp = float(stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox').pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        wp = 1.0
    if n <= 15:
        signs = np.array([[1 - 2 * ((i >> j) & 1) for j in range(n)] for i in range(2 ** n)], float)
        perm_means = (signs * d).mean(axis=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        perm_means = (signs * d).mean(axis=1)
    pp = float((np.abs(perm_means) >= abs(obs) - 1e-15).mean())
    boots = rng.choice(d, size=(n_boot, n), replace=True).mean(axis=1)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    tol = 1e-9
    return dict(n=n, mean_diff=obs, wilcoxon_p=wp, perm_p=pp, boot_ci95=ci,
                W=int((d > tol).sum()), L=int((d < -tol).sum()), T=int((np.abs(d) <= tol).sum()))

def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj

COMPARISONS = [
    # (name, expA, methodA, expB, methodB, metric, positive_means)
    ('G1_noD_minus_withD_dynerr', 'e0', 'full_zero_noD', 'e0', 'full_zero_withD', 'dynerr', 'D有帮助(noD更差)'),
    ('G1_c2_vs_ridge_err_gain', 'e0', 'c2_same_input_ridge', 'e0', 'c2', 'err', 'c2误差更低'),
    ('G1_c2_vs_ridge_lateauc_gain', 'e0', 'c2', 'e0', 'c2_same_input_ridge', 'lateauc_p1', 'c2晚段AUC更高'),
    ('G1_c2_vs_mlp_err_gain', 'e0', 'c2_same_input_mlp', 'e0', 'c2', 'err', 'c2误差更低'),
    ('G1_c2_vs_mlp_lateauc_gain', 'e0', 'c2', 'e0', 'c2_same_input_mlp', 'lateauc_p1', 'c2晚段AUC更高'),
    ('G2_A4_vs_A0_dynerr_gain', 'e1', 'A0_base', 'e1', 'A4_plusDQKS', 'dynerr', 'A4更优'),
    ('G2_A5_vs_A0_dynerr_gain', 'e1', 'A0_base', 'e1', 'A5_full_phys', 'dynerr', 'A5更优'),
    ('G2_A4_vs_fullzero_dynerr_gain', 'e0', 'full_zero_withD', 'e1', 'A4_plusDQKS', 'dynerr', 'A4更优'),
    ('G2_A5_vs_fullzero_dynerr_gain', 'e0', 'full_zero_withD', 'e1', 'A5_full_phys', 'dynerr', 'A5更优'),
    ('G3_B5_vs_fullzero_dynerr_gain', 'e0', 'full_zero_withD', 'e2', 'B5_flagship_BAD_chronos2', 'dynerr', 'B5更优'),
    ('G3_B5_vs_fullzero_lateauc_gain', 'e2', 'B5_flagship_BAD_chronos2', 'e0', 'full_zero_withD', 'lateauc_p1', 'B5更优'),
    ('G3_B3_vs_B1_dynerr_gain', 'e2', 'B1_random_hyper_ssm', 'e2', 'B3_hyper_ssm_chronos2', 'dynerr', '预训练更优'),
    ('G3_B3_vs_B0_dynerr_gain', 'e2', 'B0_pure_lpv_ssm', 'e2', 'B3_hyper_ssm_chronos2', 'dynerr', '超网络更优'),
    ('G4_D1_vs_D0_dynfpshare_drop', 'e4', 'D0_L1_no_hetero', 'e4', 'D1_hetero_only', 'dyn_fp_share', 'D1误报占比更低'),
    ('G4_D1_vs_D0_dynerr_gain', 'e4', 'D0_L1_no_hetero', 'e4', 'D1_hetero_only', 'dynerr', 'D1误差更低'),
    ('G4_D3_vs_D1_earlypcorr_drop', 'e4', 'D1_hetero_only', 'e4', 'D3_hetero_ageHSIC', 'early_partial_spearman_given_age', 'D3机龄混淆更低'),
]
rng = np.random.default_rng(20261225)
stat_rows = []
cache_um = {}
def um(exp, method):
    k = (exp, method)
    if k not in cache_um:
        cache_um[k] = unit_means(exp, method)
    return cache_um[k]

for name, ea, ma, eb, mb, metric, pos in COMPARISONS:
    A, B = um(ea, ma), um(eb, mb)
    fam_ps = []
    rows = []
    for fam in FAMS:
        aa = A[A.family == fam].set_index('unit')[metric]
        bb = B[B.family == fam].set_index('unit')[metric]
        common = aa.index.intersection(bb.index)
        d = (aa.loc[common] - bb.loc[common]).to_numpy(float)
        r = paired_test(d, rng)
        r.update(comparison=name, family=fam, metric=metric, positive_means=pos)
        rows.append(r)
        fam_ps.append(r.get('perm_p', 1.0))
    adj = holm(fam_ps)
    for r, a in zip(rows, adj):
        r['perm_p_holm'] = float(a)
        stat_rows.append(r)
pd.DataFrame(stat_rows).to_csv(AUD / 'paired_stats.csv', index=False)
log('paired stats done:', len(stat_rows), 'rows')

# ---------------- Part 6: X_v 泄漏演示诊断 ----------------
xv_diag = {}
for fam in FAMS:
    f = OUT / 'prepared' / fam / 'LEAK_DEMO_ONLY_xv_end.npy'
    if not f.exists():
        xv_diag[fam] = dict(missing=True)
        continue
    xv = np.load(f)
    m = np.load(OUT / 'prepared' / fam / 'meta.npz', allow_pickle=True)
    info = m['info'].astype(np.float64)
    te = info[:, 0] == 2
    h = te & (info[:, 3] == 1)
    e = te & (info[:, 3] == 0) & (info[:, 4] < 0.1)
    l = te & (info[:, 3] == 0) & (info[:, 4] >= 0.1)
    va = info[:, 0] == 1
    valid = np.all(np.isfinite(xv), axis=0) & (np.std(xv[va], axis=0) > 1e-12)
    xvv = xv[:, valid]
    med = np.median(xvv[va], axis=0)
    mad = np.maximum(np.median(np.abs(xvv[va] - med), axis=0), 1e-7)
    z = np.abs((xvv - med) / mad)
    s = z.max(axis=1)
    per_ch = []
    for j in range(xvv.shape[1]):
        per_ch.append(dict(col=j, auc_early=my_auc(xvv[h, j], xvv[e, j]),
                           auc_late=my_auc(xvv[h, j], xvv[l, j]),
                           abs_auc_early=my_auc(np.abs(xvv[h, j] - med[j]), np.abs(xvv[e, j] - med[j]))))
    xv_diag[fam] = dict(n_valid_cols=int(valid.sum()),
                        maxz_auc_early=my_auc(s[h], s[e]), maxz_auc_late=my_auc(s[h], s[l]),
                        per_channel=per_ch,
                        best_early_channel=max(per_ch, key=lambda r: max(r['auc_early'], 1 - r['auc_early'])),
                        best_late_channel=max(per_ch, key=lambda r: max(r['auc_late'], 1 - r['auc_late'])))
json.dump(xv_diag, open(AUD / 'xv_leak_diagnosis.json', 'w'), indent=2)
log('xv diagnosis done')

# ---------------- Part 7: 门控判定表 ----------------
def sget(exp, fam, method, col):
    d = EXP_DIRS[exp]
    df = pd.read_csv(d / f'{exp}_summary.csv')
    r = df[(df.family == fam) & (df.method == method)]
    return float(r.iloc[0][col]) if len(r) else float('nan')

gates = {}
g1 = {}
for fam in FAMS:
    wd = sget('e0', fam, 'full_zero_withD', 'dynerr')
    nd = sget('e0', fam, 'full_zero_noD', 'dynerr')
    g1[fam] = dict(withD=wd, noD=nd, ratio=nd / wd,
                   c2_err=sget('e0', fam, 'c2', 'err'),
                   ridge_err=sget('e0', fam, 'c2_same_input_ridge', 'err'),
                   mlp_err=sget('e0', fam, 'c2_same_input_mlp', 'err'),
                   c2_lateauc=sget('e0', fam, 'c2', 'lateauc_p1'),
                   ridge_lateauc=sget('e0', fam, 'c2_same_input_ridge', 'lateauc_p1'),
                   mlp_lateauc=sget('e0', fam, 'c2_same_input_mlp', 'lateauc_p1'))
gates['gate1_E0'] = g1
g2 = {}
for fam in FAMS:
    fz = sget('e0', fam, 'full_zero_withD', 'dynerr')
    g2[fam] = dict(A0=sget('e1', fam, 'A0_base', 'dynerr'),
                   A4=sget('e1', fam, 'A4_plusDQKS', 'dynerr'),
                   A5=sget('e1', fam, 'A5_full_phys', 'dynerr'), fullzero=fz,
                   A5_minus_A0=sget('e1', fam, 'A5_full_phys', 'dynerr') - sget('e1', fam, 'A0_base', 'dynerr'),
                   A4_minus_A0=sget('e1', fam, 'A4_plusDQKS', 'dynerr') - sget('e1', fam, 'A0_base', 'dynerr'),
                   A5_minus_fz=sget('e1', fam, 'A5_full_phys', 'dynerr') - fz,
                   A4_minus_fz=sget('e1', fam, 'A4_plusDQKS', 'dynerr') - fz)
gates['gate2_E1'] = g2
gates['gate2_steady_max'] = max(s.get('max_abs_out', 0) for s in steady)
gates['gate2_steady_all_lt_1e6'] = all(s.get('pass_1e6', False) for s in steady)
g3 = {}
for fam in FAMS:
    fz = sget('e0', fam, 'full_zero_withD', 'dynerr')
    b5 = sget('e2', fam, 'B5_flagship_BAD_chronos2', 'dynerr')
    g3[fam] = dict(B5=b5, fullzero=fz, B5_minus_fz=b5 - fz, le_fullzero=bool(b5 <= fz),
                   B3=sget('e2', fam, 'B3_hyper_ssm_chronos2', 'dynerr'),
                   B1=sget('e2', fam, 'B1_random_hyper_ssm', 'dynerr'),
                   B0=sget('e2', fam, 'B0_pure_lpv_ssm', 'dynerr'))
gates['gate3_E2'] = g3
gates['gate3_diverged'] = {k: v['n_diverged'] for k, v in inv.items()}

tra = pd.read_csv(EXP_DIRS['e4'] / 'e4_tra_fp_audit.csv')
g4tra = {}
for fam in FAMS:
    d0 = tra[(tra.family == fam) & (tra.method == 'D0_L1_no_hetero')].iloc[0]
    d1 = tra[(tra.family == fam) & (tra.method == 'D1_hetero_only')].iloc[0]
    g4tra[fam] = dict(D0_dyn_fp_share=float(d0['dyn_fp_share']), D1_dyn_fp_share=float(d1['dyn_fp_share']),
                      drop_pp=float(d0['dyn_fp_share'] - d1['dyn_fp_share']) * 100,
                      dyn_win_share=float(d0['dyn_win_share']))
trs = pd.read_csv(EXP_DIRS['e4'] / 'e4_trend_summary.csv')
sub = trs[trs.budget_fp100 == 1.0].copy()
sub['vname'] = sub.method.str.split('__').str[0]
sub['detector'] = sub.method.str.split('__').str[1]
g4trend = {}
for fam in FAMS:
    s = sub[(sub.family == fam) & (sub.vname == 'D1_hetero_only')]
    inst = s[s.detector == 'inst'].iloc[0]
    cum = s[s.detector != 'inst'].sort_values(['by10', 'clean10'], ascending=False)
    best = cum.iloc[0]
    g4trend[fam] = dict(inst_by10=float(inst['by10']), inst_clean10=float(inst['clean10']), inst_fp100=float(inst['fp100']),
                        best_detector=str(best['detector']), best_by10=float(best['by10']),
                        best_clean10=float(best['clean10']), best_fp100=float(best['fp100']),
                        by10_gain=float(best['by10'] - inst['by10']),
                        clean10_gain=float(best['clean10'] - inst['clean10']),
                        top3=cum.head(3)[['detector', 'by10', 'clean10', 'fp100']].to_dict('records'))
gates['gate4_E4'] = dict(tra=g4tra, trend_budget1=g4trend)
json.dump(gates, open(AUD / 'gate_tables.json', 'w'), indent=2, default=float)
log('GATE_TABLES_DONE')
print(json.dumps({k: gates[k] for k in ('gate2_steady_max', 'gate2_steady_all_lt_1e6', 'gate3_diverged')}, indent=2))
print('AUDIT_SCRIPT_COMPLETE')