"""修正 xv_leak_diagnosis.json：逐通道 AUC 必须同用 valid 列子集 xvv（原脚本误用 xv 正例列）。"""
import json
import numpy as np
from scipy import stats

OUT = '/root/autodl-tmp/gemini_exp_1225'

def auc(neg, pos):
    if len(neg) == 0 or len(pos) == 0:
        return float('nan')
    r = stats.rankdata(np.concatenate([neg, pos]))
    return float((r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))

diag = {}
for fam in ('DS02', 'DS04', 'HPC', 'HPTLPT'):
    xv = np.load(f'{OUT}/prepared/{fam}/LEAK_DEMO_ONLY_xv_end.npy')
    m = np.load(f'{OUT}/prepared/{fam}/meta.npz', allow_pickle=True)
    info = m['info'].astype(np.float64)
    te = info[:, 0] == 2
    h = te & (info[:, 3] == 1)
    e = te & (info[:, 3] == 0) & (info[:, 4] < 0.1)
    l = te & (info[:, 3] == 0) & (info[:, 4] >= 0.1)
    va = info[:, 0] == 1
    valid = np.all(np.isfinite(xv), axis=0) & (np.std(xv[va], axis=0) > 1e-12)
    orig_cols = np.flatnonzero(valid)
    xvv = xv[:, valid]
    med = np.median(xvv[va], axis=0)
    mad = np.maximum(np.median(np.abs(xvv[va] - med), axis=0), 1e-7)
    s = np.abs((xvv - med) / mad).max(axis=1)
    per_ch = []
    for j in range(xvv.shape[1]):
        per_ch.append(dict(col=j, orig_col=int(orig_cols[j]),
                           auc_early=auc(xvv[h, j], xvv[e, j]),
                           auc_late=auc(xvv[h, j], xvv[l, j]),
                           absz_auc_early=auc(np.abs((xvv[h, j] - med[j]) / mad[j]),
                                              np.abs((xvv[e, j] - med[j]) / mad[j]))))
    diag[fam] = dict(n_valid_cols=int(valid.sum()), orig_valid_cols=orig_cols.tolist(),
                     maxz_auc_early=auc(s[h], s[e]), maxz_auc_late=auc(s[h], s[l]),
                     per_channel=per_ch,
                     max_abs_auc_early_deviation=max(abs(r['auc_early'] - 0.5) for r in per_ch),
                     max_abs_auc_late_deviation=max(abs(r['auc_late'] - 0.5) for r in per_ch))
json.dump(diag, open(f'{OUT}/_gate1_audit/xv_leak_diagnosis.json', 'w'), indent=2)
for fam, d in diag.items():
    print(fam, 'maxz early/late:', round(d['maxz_auc_early'], 4), round(d['maxz_auc_late'], 4),
          'max|auc-0.5| early/late:', round(d['max_abs_auc_early_deviation'], 4), round(d['max_abs_auc_late_deviation'], 4))
print('XV_DIAG_FIXED')