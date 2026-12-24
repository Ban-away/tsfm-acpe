"""Independent-subset data foundation prep — HARD-GATED by HOLD; requires flight-level labels.
Produces (in /root/autodl-tmp/e8_1224): {f}.npz (X,Y,info), {f}.meta.npz, {f}.Yseq.npy,
{f}.e8stats.npz, {f}.order.npy, {f}.indep_counts.json — reusing the EXACT verified logic of
dyn_1360226/prep.py (windows), dynamic.py (meta), prep_yseq.py (Yseq+strict stats).
PREREQUISITE: role_pilot_0040422/{f}.json flight-level labels (part,split,u,c,b,n,hs,ph,elapsed).
If labels absent -> exit(2) with prerequisite message; NEVER fabricates labels.
"""
import os, sys, json, glob, hashlib, itertools
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, h5py
OUT = '/root/autodl-tmp/e8_1224'; DYN = '/root/autodl-tmp/dyn_1360226'
LABELS = '/root/autodl-tmp/role_pilot_0040422'
if not os.path.exists(OUT + '/LOCK_RELEASED'):
    print('HOLD: LOCK_RELEASED absent — indep_prep refuses to run.'); sys.exit(0)
f = sys.argv[1]
labp = f'{LABELS}/{f}.json'
if not os.path.exists(labp):
    print(f'PREREQUISITE MISSING: flight-level labels {labp} not found. Generate via role_pilot '
          f'label-builder at unlock; refusing to fabricate.'); sys.exit(2)
nc = f.startswith('DS')
path = sorted(glob.glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_' + f + '*.h5'))[0] if nc \
    else '/root/autodl-tmp/data/AGTF30/AGTF30_' + f + '.h5'
rows = json.load(open(labp))
RESP = [13, 3, 1, 8, 11]; COND = [0, 1, 3, 2]
def sha(b): return hashlib.sha256(np.ascontiguousarray(b).tobytes()).hexdigest()
# ---- windows (prep.py logic) ----
X = []; Y = []; info = []; Yseq = []
with h5py.File(path, 'r') as h:
    assert [h['X_s_var'][i] for i in RESP] == [b'Wf', b'T50', b'T30', b'Ps30', b'Nf']
    assert list(h['W_var'][:]) == [b'alt', b'Mach', b'TRA', b'T2']
    if not nc: assert h['X_a_var'][10] == b'N1_target'
    for sp in ['dev', 'test']:
        w = h['W_' + sp][:]; y = h['X_s_' + sp][:]; a = h['A_' + sp][:]
        req = h['X_a_' + sp][:, 10] if not nc else None
        for part, split, u, c, b, n, hs, ph, elapsed in rows:
            if split != sp: continue
            assert (a[b:b + n][:, [0, 1, 3]] == [u, c, hs]).all()
            assert sha(w[b:b + n]) == ph
            ends = np.arange(b + 127, b + n, 60); sl = ends[:, None] + np.arange(-127, 1)
            assert sl.min() >= b and sl.max() <= b + n - 1
            xx = w[sl][:, :, COND].copy()
            if not nc: xx[:, :, 3] = req[sl]
            X.append(xx.transpose(0, 2, 1).astype('f'))
            Y.append(y[ends][:, RESP].astype('f'))
            Yseq.append(y[sl][:, :, RESP].transpose(0, 2, 1).astype('f'))
            info.extend([part, u, c, hs, elapsed, j - b] for j in ends)
X = np.vstack(X); Y = np.vstack(Y); Yseq = np.vstack(Yseq); info = np.array(info, 'f8')
assert np.isfinite(X).all() and np.isfinite(Y).all() and np.isfinite(Yseq).all()
np.savez(f'{OUT}/{f}.npz', X=X, Y=Y, info=info)
# ---- meta (dynamic.py logic) ----
u = info; y = Y.astype('d'); tr, va, te = [np.flatnonzero(u[:, 0] == i) for i in range(3)]
assert (u[np.r_[tr, va], 3] == 1).all()
cut = np.quantile(np.ptp(X[tr, 3, -60:], axis=1), .75); dyn = np.ptp(X[:, 3, -60:], axis=1) > cut
center = X[tr, :, -1].mean(0, dtype='d'); sd = X[tr, :, -1].std(0, dtype='d')
xn = (X - center[None, :, None]) / sd[None, :, None]
ym = y[tr].mean(0); sy = y[tr].std(0); yn = (y - ym) / sy
curr = xn[:, :, -1].astype('d')
p = np.column_stack([np.ones(len(xn))] + [curr[:, ids].prod(1) for k in [1, 2, 3]
                   for ids in itertools.combinations_with_replacement(range(4), k)])
def ridge(z, t, ix):
    m = z[ix].astype('d'); return np.linalg.solve(m.T @ m + .001 * np.eye(m.shape[1]), m.T @ t[ix])
beta = ridge(p, yn, tr); res = yn - p @ beta; scale = res[tr].std(0)
ev = np.r_[va, te]
np.savez(f'{OUT}/{f}.meta.npz', info=u[ev], dyn=dyn[ev], cut=cut, sy=sy, beta=beta, sd=sd,
         center=center, ym=ym, scale=scale)
np.save(f'{OUT}/{f}.static.npy', res[ev].astype('f'))
# ---- Yseq + strict stats (prep_yseq logic) ----
mm = np.lib.format.open_memmap(f'{OUT}/{f}.Yseq.npy.tmp', mode='w+', dtype='float32', shape=Yseq.shape)
mm[:] = Yseq; mm.flush(); del mm; os.replace(f'{OUT}/{f}.Yseq.npy.tmp', f'{OUT}/{f}.Yseq.npy')
Ytr = Yseq[tr].astype('f8'); mx = Ytr.mean((0, 2)); sx = Ytr.std((0, 2), ddof=0) + 1e-6
Ctr = X[tr].astype('f8').mean(-1); mw = Ctr.mean(0); sw = Ctr.std(0, ddof=0) + 1e-6
assert mx.shape == (5,) and mw.shape == (4,)
np.savez(f'{OUT}/{f}.e8stats.npz', mx=mx, sx=sx, mw=mw, sw=sw, ym=ym, sy=sy,
         stats_sha256=sha(np.concatenate([mx, sx, mw, sw])))
# ---- order.npy for joint pipeline (3000 train sample + va + te) ----
tr0 = np.random.default_rng(42).choice(tr, min(3000, len(tr)), replace=False)
np.save(f'{OUT}/{f}.order.npy', np.r_[tr0, va, te])
json.dump({'n_train': int(len(tr)), 'n_val': int(len(va)), 'n_test': int(len(te)),
           'train_units': sorted(np.unique(u[tr, 1]).astype(int).tolist()),
           'val_units': sorted(np.unique(u[va, 1]).astype(int).tolist()),
           'test_units': sorted(np.unique(u[te, 1]).astype(int).tolist())},
          open(f'{OUT}/{f}.indep_counts.json', 'w'), indent=2)
print(f, 'PREP_OK train', len(tr), 'val', len(va), 'test', len(te))
