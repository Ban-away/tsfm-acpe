"""e6_rerun.py — E6 CPU复跑 reproducibility + 机龄负对照补齐（auditor t14）。CPU-only。"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import stats
OUT = Path('/root/autodl-tmp/gemini_exp_1225'); AUD = OUT/'_gate23_audit'
sys.path.insert(0, str(OUT/'code'))
from src.data.dataset import load_prepared, GasPathDataset
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.icl_retriever import apply_unit_icl_correction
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
def my_unit(fam, method, seed, res, info, dyn, secs, he):
    va = info[:, 0] == 1; te = info[:, 0] == 2
    sc = my_scores(res, va); thr = float(np.quantile(sc[va], .99, method='higher'))
    ae = np.abs(res).mean(axis=1); deg = info[:, 3] == 0; rows = []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); q = info[g]; a = deg[g]; h = ~a; d = dyn[g]
        v = sc[g]; er = ae[g]; ev = my_events(v, q[:, 2], thr)
        fh = float(secs[g][ev & a].min()/3600) if (ev & a).any() else float('nan')
        ft = int((v[h] > thr).sum()); fd = int((v[h & d] > thr).sum())
        rows.append(dict(family=fam, method=method, seed=seed, unit=int(u),
            err=float(er[h].mean()), dynerr=float(er[h & d].mean()) if (h & d).any() else np.nan,
            lateauc_p1=my_auc(v[h], v[a & (q[:, 4] >= .1)]), earlyauc_p1=my_auc(v[h], v[a & (q[:, 4] < .1)]),
            fp100=float(ev[h].mean()*6000) if h.any() else np.nan,
            by10=int(np.isfinite(fh) and fh <= 10), clean10=int(np.isfinite(fh) and fh <= 10 and ev[h].sum() == 0),
            dyn_fp_share=float(fd/ft) if ft > 0 else np.nan, thr=thr))
    return pd.DataFrame(rows), sc
def my_age(sc, info):
    te = info[:, 0] == 2; deg = info[:, 3] == 0; cum = np.zeros(len(info))
    ta, fa, ep = [], [], []
    for u in np.unique(info[te, 1]):
        g = np.flatnonzero(te & (info[:, 1] == u)); g = g[np.lexsort((info[g, 5], info[g, 2]))]
        cum[g] = np.arange(len(g))*60/3600; cyc = info[g, 2]; a = deg[g]; h = ~a; early = a & (info[g, 4] < .1)
        if h.any() and early.any():
            ta.append(my_auc(cum[g][h], cum[g][early])); fa.append(my_auc(cyc[h].astype(float), cyc[early].astype(float)))
            sel = h | early; cov = np.column_stack([cum[g][sel], cum[g][sel]**2, cyc[sel], cyc[sel]**2])
            rx = stats.rankdata(sc[g][sel]); ry = stats.rankdata(a[sel].astype(float))
            rc = np.column_stack([np.ones(sel.sum()), *[stats.rankdata(cov[:, j]) for j in range(4)]])
            ex = rx-rc@np.linalg.lstsq(rc, rx, rcond=None)[0]; ey = ry-rc@np.linalg.lstsq(rc, ry, rcond=None)[0]
            if np.std(ex) >= 1e-12 and np.std(ey) >= 1e-12: ep.append(float(stats.pearsonr(ex, ey).statistic))
    return dict(time_only_early_auc=float(np.nanmean(ta)), flight_only_early_auc=float(np.nanmean(fa)),
                early_partial_spearman_given_age=float(np.nanmean(ep)))

arch = pd.read_csv(OUT/'e6_icl_transfer'/'e6_units.csv')
res_rep = {}; age_rows = []
for tgt in ['HPTLPT', 'DS04']:
    b = load_prepared(OUT/'prepared'/tgt)
    ev = np.r_[b.va_idx, b.te_idx]
    tok = np.load(OUT/'cache'/tgt/'chronos2.tokens.npy', mmap_mode='r')
    glb = np.load(OUT/'cache'/tgt/'chronos2.global.npy', mmap_mode='r')
    ds = GasPathDataset(b, ev, tok[ev], glb[ev])
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False)
    ck = OUT/'e2_slow_fast'/f'DS02.B3_hyper_ssm_chronos2_s42.pt'
    model = SlowFastPhysicsTSFM(tsfm_global_dim=32, tsfm_token_dim=32, n_states=32, cdyn_dim=b.C_dyn.shape[1],
                                fusion_mode='hypernet', use_phys_attn=False, use_hetero=False)
    model.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['weights']); model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            p, _, _ = model(batch['U'], batch['D'], batch['C_dyn'], batch.get('h_tokens'), batch.get('h_global'))
            preds.append(p.numpy())
    p_ev = np.vstack(preds).astype(np.float32)
    res_raw = (b.res_sy[ev]-p_ev*b.scale[None, :]).astype(np.float32)
    info = b.info[ev]; va_m = info[:, 0] == 1; te_m = info[:, 0] == 2
    arms = {'zs_from_DS02': res_raw}
    r_rnd, _ = apply_unit_icl_correction(res_raw, info, b.C_dyn[ev], va_m, te_m, healthy_flights_per_unit=5, top_k=8, random_control=True, seed=42)
    r_icl, _ = apply_unit_icl_correction(res_raw, info, b.C_dyn[ev], va_m, te_m, healthy_flights_per_unit=5, top_k=8, random_control=False, seed=42)
    arms['icl_random_ctrl_DS02'] = r_rnd; arms['icl_knn_DS02'] = r_icl
    for mname, res in arms.items():
        mine, sc = my_unit(tgt, mname, 42, res, info, b.dyn[ev], b.secs[ev], b.half_early[ev])
        ref = arch[(arch.family == tgt) & (arch.method == mname) & (arch.seed == 42)]
        mg = ref.merge(mine, on=['family', 'method', 'seed', 'unit'], suffixes=('_a', '_m'))
        worst = 0.0; nbad = 0
        for c in ['err', 'dynerr', 'lateauc_p1', 'earlyauc_p1', 'fp100', 'by10', 'clean10', 'dyn_fp_share', 'thr']:
            if c+'_a' in mg.columns:
                a = mg[c+'_a'].to_numpy(float); bb = mg[c+'_m'].to_numpy(float)
                ok = np.isclose(a, bb, rtol=1e-5, atol=1e-8, equal_nan=True)
                rel = np.abs(a-bb)/np.maximum(np.abs(a), 1e-30); rel[~np.isfinite(a) & ~np.isfinite(bb)] = 0
                worst = max(worst, float(np.nanmax(rel)) if len(rel) else 0); nbad += int((~ok).sum())
        res_rep[f'{tgt}/{mname}'] = dict(n_units=len(mg), worst_rel_diff=worst, n_bad=nbad)
        age_rows.append(dict(family=tgt, method=mname, seed=42, **my_age(sc, info)))
    log(f'{tgt} rerun done')
pd.DataFrame(age_rows).to_csv(AUD/'e6_age_controls_filled.csv', index=False)
json.dump(dict(rerun=res_rep, age_controls=age_rows,
               note='CPU re-run seed42 HPTLPT/DS04 3 arms; metrics independently recomputed; ICL correction via source module (reproducibility); rtol 1e-5 (float32 CPU vs GPU)'),
          open(AUD/'e6_rerun.json', 'w'), indent=2)
log('E6_RERUN_COMPLETE', {k: v['worst_rel_diff'] for k, v in res_rep.items()})