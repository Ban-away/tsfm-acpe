import numpy as np
from scipy import stats
for fam in ('HPC', 'HPTLPT'):
    xv = np.load(f'/root/autodl-tmp/gemini_exp_1225/prepared/{fam}/LEAK_DEMO_ONLY_xv_end.npy')
    m = np.load(f'/root/autodl-tmp/gemini_exp_1225/prepared/{fam}/meta.npz', allow_pickle=True)
    info = m['info'].astype(np.float64)
    te = info[:, 0] == 2
    h = te & (info[:, 3] == 1)
    e = te & (info[:, 3] == 0) & (info[:, 4] < 0.1)
    va = info[:, 0] == 1
    valid = np.all(np.isfinite(xv), axis=0) & (np.std(xv[va], axis=0) > 1e-12)
    print(fam, 'valid cols:', np.flatnonzero(valid), 'n_h', int(h.sum()), 'n_e', int(e.sum()))
    xvv = xv[:, valid]
    for j in range(xvv.shape[1]):
        c = xvv[:, j]
        ch, ce = c[h], c[e]
        r = stats.rankdata(np.concatenate([ch, ce]))
        auc = (r[len(ch):].sum() - len(ce) * (len(ce) + 1) / 2) / (len(ch) * len(ce))
        print(f'  col{j}: h[{np.min(ch):.4g},{np.max(ch):.4g}] e[{np.min(ce):.4g},{np.max(ce):.4g}] auc={auc:.6f} nan_h={np.isnan(ch).sum()} nan_e={np.isnan(ce).sum()} uniq_h={len(np.unique(ch))} uniq_e={len(np.unique(ce))}')