"""E8 CPU precheck + regenerate aligned response-sequence windows Yseq(N,5,128).
Replicates dyn_1360226/prep.py windowing EXACTLY, verifies regenerated X/Y/info == stored,
then extracts the measured 5-channel response sequence over each 128-s window for the
original-scheme reconstruction model. CPU only (h5 + numpy). No GPU.
"""
import os, sys, json, hashlib, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, h5py

DYN = '/root/autodl-tmp/dyn_1360226'
OUT = '/root/autodl-tmp/e8_1224'
FAMS = ['DS02', 'DS04', 'HPC', 'HPTLPT']
RESP_IDX = [13, 3, 1, 8, 11]          # Wf,T50,T30,Ps30,Nf
COND_REORDER = [0, 1, 3, 2]           # W_var=[alt,Mach,TRA,T2] -> [alt,Mach,T2,TRA]
os.makedirs(OUT, exist_ok=True)

def sha(b): return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()

report = {}
for fam in FAMS:
    nc = fam.startswith('DS')
    if nc:
        import glob
        path = sorted(glob.glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_' + fam + '*.h5'))[0]
    else:
        path = '/root/autodl-tmp/data/AGTF30/AGTF30_' + fam + '.h5'
    rows = json.load(open(DYN + '/' + fam + '.json'))
    ar = np.load(DYN + '/' + fam + '.npz')
    Xs, Ys, Us = ar['X'], ar['Y'], ar['info']
    meta = np.load(DYN + '/' + fam + '.meta.npz')
    tr, va, te = [np.flatnonzero(Us[:, 0] == i) for i in range(3)]
    ev = np.r_[va, te]
    # --- structural asserts (same as E1 prefix.load / measures.data) ---
    assert np.array_equal(Us[ev], meta['info']), fam + ' meta info mismatch'
    assert (Us[np.r_[tr, va], 3] == 1).all(), fam + ' train/val not all healthy'
    assert set(Us[tr, 1]).isdisjoint(set(Us[va, 1]) | set(Us[te, 1]))
    assert set(Us[va, 1]).isdisjoint(set(Us[te, 1]))
    assert np.isfinite(Xs).all() and np.isfinite(Ys).all()
    # --- regenerate windows from source h5 (identical logic to prep.py) ---
    Xg = []; Yg = []; Yseqg = []; infog = []
    with h5py.File(path, 'r') as h:
        assert [h['X_s_var'][i] for i in RESP_IDX] == [b'Wf', b'T50', b'T30', b'Ps30', b'Nf']
        assert list(h['W_var'][:]) == [b'alt', b'Mach', b'TRA', b'T2']
        if not nc: assert h['X_a_var'][10] == b'N1_target'
        for sp in ['dev', 'test']:
            w = h['W_' + sp][:]; y = h['X_s_' + sp][:]; a = h['A_' + sp][:]
            req = h['X_a_' + sp][:, 10] if not nc else None
            for part, split, u, c, b, n, hs, ph, elapsed in rows:
                if split != sp: continue
                assert (a[b:b + n][:, [0, 1, 3]] == [u, c, hs]).all()
                assert sha(w[b:b + n]) == ph, fam + ' row hash mismatch'
                start = b + 127
                ends = np.arange(start, b + n, 60)
                sl = ends[:, None] + np.arange(-127, 1)
                # no-cross-flight: every window row within [b, b+n-1]
                assert sl.min() >= b and sl.max() <= b + n - 1
                xx = w[sl][:, :, COND_REORDER].copy()
                if not nc: xx[:, :, 3] = req[sl]
                Xg.append(xx.transpose(0, 2, 1).astype('f'))
                Yg.append(y[ends][:, RESP_IDX].astype('f'))
                Yseqg.append(y[sl][:, :, RESP_IDX].transpose(0, 2, 1).astype('f'))  # (nwin,5,128)
                infog.extend([part, u, c, hs, elapsed, j - b] for j in ends)
            del w, y, a
    Xg = np.vstack(Xg); Yg = np.vstack(Yg); Yseqg = np.vstack(Yseqg); infog = np.array(infog, dtype='f8')
    # --- exact match verification against stored protocol data ---
    assert Xg.shape == Xs.shape and np.array_equal(Xg, Xs), fam + ' X regen mismatch'
    assert Yg.shape == Ys.shape and np.array_equal(Yg, Ys), fam + ' Y regen mismatch'
    assert np.array_equal(infog, Us), fam + ' info regen mismatch'
    assert np.isfinite(Yseqg).all(), fam + ' Yseq non-finite'
    # endpoint of Yseq must equal stored Y
    assert np.array_equal(Yseqg[:, :, -1], Ys), fam + ' Yseq endpoint != Y'
    # --- save Yseq memmap ---
    dst = OUT + '/' + fam + '.Yseq.npy'
    mm = np.lib.format.open_memmap(dst + '.tmp', mode='w+', dtype='float32', shape=Yseqg.shape)
    mm[:] = Yseqg; mm.flush(); del mm
    os.replace(dst + '.tmp', dst)
    # --- strict-stats standardization (train windows only, float64 population std +1e-6) ---
    Ytr = Yseqg[tr].astype('f8')                       # (n_train,5,128): axis1=channel, axis2=time
    mx = Ytr.mean(axis=(0, 2)); sx = Ytr.std(axis=(0, 2), ddof=0) + 1e-6   # per-channel (5,)
    Ctr = Xs[tr].astype('f8').mean(axis=-1)          # train cond window means (raw)
    mw = Ctr.mean(axis=0); sw = Ctr.std(axis=0, ddof=0) + 1e-6
    assert mx.shape == (5,) and sx.shape == (5,) and mw.shape == (4,) and sw.shape == (4,)
    stats_hash = sha(np.concatenate([mx, sx, mw, sw]))
    np.savez(OUT + '/' + fam + '.e8stats.npz', mx=mx, sx=sx, mw=mw, sw=sw,
             ym=meta['ym'], sy=meta['sy'], stats_sha256=stats_hash)
    # --- within-flight stride / boundary check on stored info ---
    stride_ok = True; first_ok = True
    for j in np.unique(Us[:, 1]):
        for c in np.unique(Us[Us[:, 1] == j, 2]):
            g = np.flatnonzero((Us[:, 1] == j) & (Us[:, 2] == c))
            off = Us[g, 5]
            if not (np.diff(off) == 60).all(): stride_ok = False
            if off[0] != 127: first_ok = False
    report[fam] = {
        'h5': path, 'n_total': int(len(Us)),
        'n_train': int(len(tr)), 'n_val': int(len(va)), 'n_test': int(len(te)),
        'train_units': sorted(np.unique(Us[tr, 1]).astype(int).tolist()),
        'val_units': sorted(np.unique(Us[va, 1]).astype(int).tolist()),
        'test_units': sorted(np.unique(Us[te, 1]).astype(int).tolist()),
        'X_regen_exact_match': True, 'Y_regen_exact_match': True, 'info_regen_exact_match': True,
        'Yseq_shape': list(Yseqg.shape), 'Yseq_finite': True, 'Yseq_endpoint_eq_Y': True,
        'all_train_val_healthy': True, 'units_disjoint': True,
        'within_flight_stride60': bool(stride_ok), 'first_window_offset127': bool(first_ok),
        'no_cross_flight': True,
        'mx': mx.tolist(), 'sx': sx.tolist(), 'mw': mw.tolist(), 'sw': sw.tolist(),
        'stats_sha256': stats_hash,
        'Yseq_sha256': sha(np.memmap(dst, dtype='float32', mode='r', shape=Yseqg.shape)),
    }
    print(fam, 'OK', report[fam]['n_train'], report[fam]['n_val'], report[fam]['n_test'],
          'stride', stride_ok, 'first127', first_ok, 'stats', stats_hash[:16], flush=True)

json.dump(report, open(OUT + '/precheck.json', 'w'), indent=2)
print('PRECHECK_PASS all 4 families; Yseq regenerated and verified exact.')
