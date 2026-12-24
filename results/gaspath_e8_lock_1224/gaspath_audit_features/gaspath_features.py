"""Gas-path full-channel + high-coverage combination feature audit (per subset).
NO model training / no tuning. Channels = W4 + X_s14 + X_v14 + T10 = 42 (+AGTF30 X_a12 auxiliary).
Window-end points regenerated from source h5 via prep.py logic (no cross-flight). Full arrays loaded
contiguously into RAM (server ~500GB), indexed in numpy; statistics GPU-accelerated (torch):
batched Spearman via rank+matmul, batched early-vs-healthy AUC via torch.searchsorted, cross-corr
matmul. High-coverage channel combinations (groups/top-K/low-age/random controls/leave-one-out).
Usage: gaspath_features.py FAMILY GPU
"""
import os, sys, json, time, glob, hashlib, itertools
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['MKL_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[2] if len(sys.argv) > 2 else '0'
import numpy as np, h5py, torch
torch.set_num_threads(1)
sys.path.insert(0, '/root/autodl-tmp/joint_1224')
from measures import auc as mauc
FAM = sys.argv[1]
OUT = '/root/autodl-tmp/gaspath_audit_features'; os.makedirs(OUT, exist_ok=True)
NC = FAM.startswith('DS')
path = sorted(glob.glob('/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_' + FAM + '*.h5'))[0] if NC \
    else '/root/autodl-tmp/data/AGTF30/AGTF30_' + FAM + '.h5'
GROUPS = ['W', 'X_s', 'X_v', 'T']
t0 = time.time()
def log(*s): print(time.strftime('%T'), FAM, *s, flush=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

with h5py.File(path, 'r') as h:
    names = {g: [x.decode() for x in h[g + '_var'][:]] for g in GROUPS}
    Aall = [h['A_dev'][:], h['A_test'][:]]
    A = np.vstack(Aall); Ndev = len(Aall[0])
    # full contiguous load of channel groups (dev+test)
    mats = []
    for g in GROUPS:
        mats.append(np.vstack([h[g + '_dev'][:], h[g + '_test'][:]]).astype('f4'))
    M = np.concatenate(mats, axis=1)            # (N,42)
    aux = None; aux_names = []
    if not NC and 'X_a_dev' in h:
        aux_names = [x.decode() for x in h['X_a_var'][:]]
        aux = np.vstack([h['X_a_dev'][:], h['X_a_test'][:]]).astype('f4')
chan_names = names['W'] + names['X_s'] + names['X_v'] + names['T']
C = len(chan_names)
unit = A[:, 0].astype(int); cyc = A[:, 1].astype(int); hs = A[:, 3].astype(float)
N = len(A)
hours = np.zeros(N); elapsed = np.full(N, -1.0); deg = (hs == 0)
uchange = np.r_[True, unit[1:] != unit[:-1]]; ustarts = np.flatnonzero(uchange); uends = np.r_[ustarts[1:], N]
for us, ue in zip(ustarts, uends):
    n = ue - us; hours[us:ue] = np.arange(n) / 3600.0
    d = deg[us:ue]
    if d.any():
        onset = np.flatnonzero(d)[0]; nd = int(d.sum()); elapsed[us + onset:ue] = np.arange(nd) / max(nd, 1)
change = np.r_[True, (unit[1:] != unit[:-1]) | (cyc[1:] != cyc[:-1])]
starts = np.flatnonzero(change); ends_b = np.r_[starts[1:], N]
win_idx = np.concatenate([np.arange(b + 127, e, 60) for b, e in zip(starts, ends_b) if e - b >= 128])
Nwin = len(win_idx)
V = M[win_idx]                                  # (Nwin,42) fast RAM index
w_unit = unit[win_idx]; w_cyc = cyc[win_idx]; w_deg = deg[win_idx]
w_hours = hours[win_idx]; w_elapsed = elapsed[win_idx]
healthy = ~w_deg; early = w_deg & (w_elapsed < .1)
log('rows', N, 'flights', len(starts), 'windows', Nwin, 'deg', int(w_deg.sum()), 'early', int(early.sum()), 'load_s', round(time.time()-t0,1))
# completeness (full array)
nan_frac = np.isnan(M).mean(0); inf_frac = np.isinf(M).mean(0)
del M, mats

# ---------- GPU helpers ----------
def rank(x):
    order = torch.argsort(x, dim=0)
    r = torch.empty_like(order, dtype=torch.float64)
    ar = torch.arange(x.shape[0], device=dev, dtype=torch.float64)[:, None].expand(-1, x.shape[1])
    r.scatter_(0, order, ar); return r
def spearman_mat(X, Y):
    rx = rank(X); ry = rank(Y); rx = rx - rx.mean(0); ry = ry - ry.mean(0)
    rx = rx / rx.norm(dim=0).clamp_min(1e-12); ry = ry / ry.norm(dim=0).clamp_min(1e-12)
    return rx.T @ ry
def batch_auc(scores, hm, em):
    sh = scores[hm].T.contiguous(); se = scores[em].T.contiguous()   # (K,Nh),(K,Ne)
    if sh.shape[1] == 0 or se.shape[1] == 0: return torch.full((scores.shape[1],), float('nan'), device=dev)
    srt = sh.sort(dim=1).values
    left = torch.searchsorted(srt, se, right=False); right = torch.searchsorted(srt, se, right=True)
    return (left + right).double().mean(1) / (2 * sh.shape[1])

Vt = torch.tensor(V, dtype=torch.float64, device=dev)
hi = torch.tensor(healthy, device=dev); ei = torch.tensor(early, device=dev); di = torch.tensor(w_deg.astype('f8'), device=dev)
hrs = torch.tensor(w_hours, dtype=torch.float64, device=dev); flt = torch.tensor(w_cyc.astype('f8'), device=dev)
Tt = Vt[:, 32:42]
with torch.no_grad():
    sp_T = spearman_mat(Vt, Tt).cpu().numpy()
    sp_hours = spearman_mat(Vt, hrs[:, None]).cpu().numpy()[:, 0]
    sp_flight = spearman_mat(Vt, flt[:, None]).cpu().numpy()[:, 0]
    sp_deg = spearman_mat(Vt, di[:, None]).cpu().numpy()[:, 0]
    r_dh = float(spearman_mat(di[:, None], hrs[:, None])[0, 0])
    Vc = Vt - Vt.mean(0); Vn = Vc / Vc.norm(dim=0).clamp_min(1e-12); xcorr = (Vn.T @ Vn).cpu().numpy()
    partial = (sp_deg - sp_hours * r_dh) / np.sqrt(np.maximum(1 - sp_hours**2, 1e-9) * max(1 - r_dh**2, 1e-9))
    Vh = Vt[hi]; Vd = Vt[di.bool()]
    mh = Vh.mean(0); md = Vd.mean(0) if len(Vd) else mh
    sh = Vh.std(0).clamp_min(1e-9); sd = Vd.std(0).clamp_min(1e-9) if len(Vd) else sh
    pooled = torch.sqrt((sh**2 + sd**2) / 2).clamp_min(1e-9)
    amp = ((md - mh) / sh).cpu().numpy(); snr = ((md - mh).abs() / pooled).cpu().numpy()
    std_all = Vt.std(0).cpu().numpy()
    # robust |z| (healthy median/MAD), matches measures.robust
    med = Vh.median(0).values; mad = (Vh - med).abs().median(0).values.clamp_min(1e-7)
    Z = ((Vt - med).abs() / mad)                      # (Nwin,42)
early_auc = np.full(C, np.nan)
if early.sum() > 0 and healthy.sum() > 0:
    vh = V[healthy]; ve = V[early]
    for c in range(C):
        early_auc[c] = 0.5 if (np.std(vh[:, c]) == 0 and np.std(ve[:, c]) == 0) else mauc(vh[:, c], ve[:, c])
xc = xcorr.copy(); np.fill_diagonal(xc, 0); red_max = np.abs(xc).max(1); red_mean = np.abs(xc).mean(1)
sp_T_max = np.abs(sp_T).max(1); const_frac = (std_all == 0).astype(float)
# single-channel csv
import pandas as pd
rows = []
for c in range(C):
    grp = 'W' if c < 4 else 'X_s' if c < 18 else 'X_v' if c < 32 else 'T'
    rows.append([FAM, chan_names[c], grp, float(nan_frac[c]), float(inf_frac[c]), float(const_frac[c]),
                 float(sp_T_max[c]), float(amp[c]), float(snr[c]), float(sp_hours[c]), float(sp_flight[c]),
                 float(sp_deg[c]), float(partial[c]), float(early_auc[c]), float(red_max[c]), float(red_mean[c])])
scols = 'dataset channel group nan_frac inf_frac constant_frac spearman_T_max amp_change snr spearman_hours spearman_flight spearman_deg partial_deg_given_hours early_auc redundancy_max redundancy_mean'.split()
pd.DataFrame(rows, columns=scols).to_csv(f'{OUT}/{FAM}.channel_features.csv', index=False)

# ---------- high-coverage combinations ----------
idx = {n: i for i, n in enumerate(chan_names)}
def ci(*ns): return [idx[n] for n in ns if n in idx]
Xs = list(range(4, 18)); Xv = list(range(18, 32)); W = list(range(4)); T = list(range(32, 42))
combos = []  # (label, [indices])
def add(label, cols):
    cols = sorted(set(cols))
    if cols: combos.append((label, cols))
add('W4', W); add('X_s14', Xs); add('X_v14', Xv); add('X_s+X_v28', Xs + Xv); add('T10', T)
add('all42', list(range(42))); add('X_s+T24', Xs + T); add('W4+X_s18', W + Xs); add('W4+X_v18', W + Xv)
add('W4+X_s+X_v32', W + Xs + Xv); add('W4+all38', W + Xs + Xv + T)
# current-scheme reference input (4 conditions + 5 health responses) for direct comparison
add('current_W4+5resp', W + ci('Wf', 'T50', 'T30', 'Ps30', 'Nf')); add('5resp_only', ci('Wf', 'T50', 'T30', 'Ps30', 'Nf'))
temp = ci('T24','T30','T48','T50','T40'); pres = ci('P15','P2','P21','P24','Ps30','P40','P50','P30','P45')
flow = ci('W21','W22','W25','W31','W32','W48','W50','Wf'); speed = ci('Nf','Nc'); surge = ci('SmFan','SmLPC','SmHPC'); phi = ci('phi')
for lab, g in [('temp', temp), ('pressure', pres), ('flow', flow), ('speed', speed), ('surge', surge), ('phi', phi)]:
    add('grp_' + lab, g); add('W4+grp_' + lab, W + g)
add('grp_temp+pres', temp + pres); add('grp_temp+pres+flow', temp + pres + flow)
add('grp_all_phys', temp + pres + flow + speed); add('grp_all_phys+surge', temp + pres + flow + speed + surge)
# top-K by degradation sensitivity
order_deg = np.argsort(-sp_T_max)
for k in [3, 5, 8, 10, 14]:
    add(f'topDeg{k}', order_deg[:k].tolist())
    add(f'W4+topDeg{k}', W + order_deg[:k].tolist())
# low-age subsets (|spearman_hours|<0.3) and top-deg among low-age
low_age = np.flatnonzero(np.abs(sp_hours) < 0.3).tolist()
add('lowAge_all', low_age)
la_deg = sorted(low_age, key=lambda i: -sp_T_max[i])
for k in [3, 5, 8, 10]:
    add(f'lowAge_topDeg{k}', la_deg[:k]); add(f'W4+lowAge_topDeg{k}', W + la_deg[:k])
# top-deg pairs
top6 = order_deg[:6].tolist()
for a, b in itertools.combinations(top6, 2): add(f'pair_{chan_names[a]}_{chan_names[b]}', [a, b])
# leave-one-out from X_s+X_v28
full28 = Xs + Xv
for c in full28: add(f'loo28_drop_{chan_names[c]}', [x for x in full28 if x != c])
# random controls (fixed seed)
rng = np.random.default_rng(20261224)
for r in range(24):
    k = int(rng.integers(3, 15)); cols = rng.choice(42, size=k, replace=False).tolist()
    add(f'rand{r}_k{k}', cols)
# condition+single sensor mixes (each sensor with W4)
for c in Xs + Xv: add(f'W4+{chan_names[c]}', W + [c])
log('combinations', len(combos))

# GPU batched combination scores + AUC
K = len(combos)
Mmask = np.zeros((42, K), 'f4'); cnt = np.zeros(K)
for j, (lab, cols) in enumerate(combos):
    Mmask[cols, j] = 1.0; cnt[j] = len(cols)
Mt = torch.tensor(Mmask, dtype=torch.float64, device=dev)
with torch.no_grad():
    mean_score = (Z @ Mt) / torch.tensor(cnt, dtype=torch.float64, device=dev)[None, :]   # (Nwin,K) matmul
    auc_mean = batch_auc(mean_score, hi, ei).cpu().numpy()
    # max score chunked
    auc_max = np.full(K, np.nan); age_sp = np.full(K, np.nan); deg_snr = np.full(K, np.nan)
    max_scores = torch.empty((Nwin, K), dtype=torch.float64, device=dev)
    CH = 24
    for j0 in range(0, K, CH):
        je = min(j0 + CH, K)
        for j in range(j0, je):
            cols = combos[j][1]
            max_scores[:, j] = Z[:, cols].max(1).values
    auc_max = batch_auc(max_scores, hi, ei).cpu().numpy()
    age_sp = spearman_mat(max_scores, hrs[:, None]).cpu().numpy()[:, 0]
    # deg SNR of max score
    ms_h = max_scores[hi]; ms_d = max_scores[di.bool()]
    mh2 = ms_h.mean(0); md2 = ms_d.mean(0) if len(ms_d) else mh2
    sh2 = ms_h.std(0).clamp_min(1e-9); sd2 = ms_d.std(0).clamp_min(1e-9) if len(ms_d) else sh2
    deg_snr = ((md2 - mh2).abs() / torch.sqrt((sh2**2 + sd2**2) / 2).clamp_min(1e-9)).cpu().numpy()
    del max_scores, mean_score
# redundancy per combo (mean pairwise |xcorr|)
red_combo = np.zeros(K)
for j, (lab, cols) in enumerate(combos):
    if len(cols) > 1:
        sub = xc[np.ix_(cols, cols)]; red_combo[j] = np.abs(sub).mean()
crows = []
for j, (lab, cols) in enumerate(combos):
    crows.append([FAM, lab, len(cols), ';'.join(chan_names[c] for c in cols),
                  float(auc_max[j]), float(auc_mean[j]), float(age_sp[j]), float(deg_snr[j]), float(red_combo[j])])
ccols = 'dataset combo n_channels channels early_auc_max early_auc_mean age_spearman deg_snr redundancy'.split()
cdf = pd.DataFrame(crows, columns=ccols)
cdf.to_csv(f'{OUT}/{FAM}.channel_combinations.csv', index=False)
np.savez_compressed(f'{OUT}/{FAM}.features.npz', V=V, win_idx=win_idx, unit=w_unit, cyc=w_cyc, deg=w_deg,
                    hours=w_hours, elapsed=w_elapsed, xcorr=xcorr.astype('f4'), sp_T=sp_T.astype('f4'),
                    channel_names=np.array(chan_names), combo_labels=np.array([c[0] for c in combos]),
                    combo_auc_max=auc_max.astype('f4'), combo_auc_mean=auc_mean.astype('f4'),
                    combo_age=age_sp.astype('f4'), aux=aux if aux is not None else np.zeros((0,0)), aux_names=np.array(aux_names))
meta = {'family': FAM, 'path': path, 'n_rows': N, 'n_flights': len(starts), 'n_windows': Nwin,
        'n_deg_windows': int(w_deg.sum()), 'n_early': int(early.sum()), 'n_channels': C, 'n_combos': K,
        'channel_names': chan_names, 'aux_names': aux_names, 'seconds': round(time.time()-t0,1), 'device': dev,
        'sha256': hashlib.sha256(open(f'{OUT}/{FAM}.channel_features.csv','rb').read()).hexdigest()}
json.dump(meta, open(f'{OUT}/{FAM}.meta.json', 'w'), indent=2)
# top combos by early AUC (max) with low age
good = cdf[(cdf.age_spearman.abs() < 0.5)].sort_values('early_auc_max', ascending=False)
log('DONE windows', Nwin, 'combos', K, 'sec', round(time.time()-t0,1))
log('TOP early combos (|age|<0.5):', good.head(6)[['combo','early_auc_max','age_spearman']].values.tolist())
log('TOP single deg-sensitive low-age:', [(chan_names[i], round(float(sp_T_max[i]),3), round(float(sp_hours[i]),3), round(float(early_auc[i]),3)) for i in np.argsort(-(sp_T_max*(1-np.abs(sp_hours))))[:8]])
