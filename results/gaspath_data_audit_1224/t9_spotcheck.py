# t9 independent completeness spot-check (CPU): DS02/DS04/HPC vs t8 channel_features.csv + meta.json.
# Recomputes nan/inf fractions (full raw array), window-endpoint constant flags, window/early counts.
import h5py, numpy as np, json, sys
import pandas as pd

OUT = '/root/autodl-tmp/_t9_work'
CASES = {
 'DS02': '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5',
 'DS04': '/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5',
 'HPC':  '/root/autodl-tmp/data/AGTF30/data_set/AGTF30_HPC.h5',
}
GROUPS = ['W', 'X_s', 'X_v', 'T']
res = {}
for fam, path in CASES.items():
    try:
        h = h5py.File(path, 'r')
    except FileNotFoundError:
        # locate AGTF30 file if path differs
        import glob
        cand = glob.glob(f'/root/autodl-tmp/data/**/*{fam}*.h5', recursive=True)
        if not cand:
            res[fam] = {'error': 'h5 not found'}; continue
        h = h5py.File(cand[0], 'r'); path = cand[0]
    names = {g: [x.decode() for x in h[g + '_var'][:]] for g in GROUPS}
    A = np.vstack([h['A_dev'][:], h['A_test'][:]])
    mats = [np.vstack([h[g + '_dev'][:], h[g + '_test'][:]]).astype('f4') for g in GROUPS]
    M = np.concatenate(mats, axis=1)
    chan = names['W'] + names['X_s'] + names['X_v'] + names['T']
    nan_frac = np.isnan(M).mean(0); inf_frac = np.isinf(M).mean(0)
    unit = A[:, 0].astype(int); cyc = A[:, 1].astype(int); hs = A[:, 3].astype(float)
    N = len(A); deg = (hs == 0)
    hours = np.zeros(N); elapsed = np.full(N, -1.0)
    uchange = np.r_[True, unit[1:] != unit[:-1]]; us = np.flatnonzero(uchange); ue = np.r_[us[1:], N]
    for a, b in zip(us, ue):
        n = b - a; hours[a:b] = np.arange(n) / 3600.0
        d = deg[a:b]
        if d.any():
            on = np.flatnonzero(d)[0]; nd = int(d.sum()); elapsed[a + on:b] = np.arange(nd) / max(nd, 1)
    change = np.r_[True, (unit[1:] != unit[:-1]) | (cyc[1:] != cyc[:-1])]
    starts = np.flatnonzero(change); ends = np.r_[starts[1:], N]
    win = np.concatenate([np.arange(b + 127, e, 60) for b, e in zip(starts, ends) if e - b >= 128])
    V = M[win]
    const = (V.std(0) == 0).astype(float)
    w_deg = deg[win]; w_el = elapsed[win]
    early = w_deg & (w_el < .1)
    meta = json.load(open(f'/root/autodl-tmp/gaspath_audit_features/{fam}.meta.json'))
    cf = pd.read_csv(f'/root/autodl-tmp/gaspath_audit_features/{fam}.channel_features.csv')
    assert list(cf.channel) == chan, f'{fam} channel order mismatch'
    d_nan = float(np.max(np.abs(cf.nan_frac.values - nan_frac)))
    d_inf = float(np.max(np.abs(cf.inf_frac.values - inf_frac)))
    d_const = float(np.max(np.abs(cf.constant_frac.values - const)))
    res[fam] = {
        'path': path, 'n_rows': N, 'n_flights': int(len(starts)), 'n_windows': int(len(win)),
        'n_deg_windows': int(w_deg.sum()), 'n_early': int(early.sum()),
        'meta_match': {'n_rows': N == meta['n_rows'], 'n_flights': len(starts) == meta['n_flights'],
                       'n_windows': len(win) == meta['n_windows'], 'n_deg_windows': int(w_deg.sum()) == meta['n_deg_windows'],
                       'n_early': int(early.sum()) == meta['n_early']},
        'max_abs_diff_vs_t8': {'nan_frac': d_nan, 'inf_frac': d_inf, 'constant_frac': d_const},
        'nan_channels': [chan[i] for i in np.flatnonzero(nan_frac > 0)],
        'constant_channels': [chan[i] for i in np.flatnonzero(const > 0)],
    }
    h.close()
    print(fam, 'done', flush=True)
json.dump(res, open(f'{OUT}/t9_spotcheck.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
print('SPOTCHECK_DONE')