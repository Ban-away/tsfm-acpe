import numpy as np
RES = "/root/autodl-tmp/code/runs/full_validation"
def metrics(pred, y):
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
    prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0; fpr = fp/(~y).sum() if (~y).sum() else 0
    return prec, rec, f1, fpr
def persist_mask(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
def consec(pred, k):
    if k == 1: return pred
    return np.array([pred[i:i+k].all() for i in range(len(pred)-k+1)] + [False]*(k-1))
for tag, name in [("diag_skab_s42", "SKAB"), ("diag_fdi_s42", "FDI")]:
    d = np.load(f"{RES}/p0_unified_{tag}.npz", allow_pickle=True)
    sq = d["sq_channel"]; y = d["y"]; scores = d["scores"]
    thr = np.percentile(scores[~y], 99)
    ch_thr = np.percentile(sq[~y], 99, axis=0)
    high = sq > ch_thr
    sudden = persist_mask(high, 2) | (high.sum(axis=1) >= 3)
    grad_raw = scores >= thr
    print(f"\n=== {name} (故障{y.sum()}/健康{(~y).sum()}) ===")
    print("分支 | 精确率 召回 F1 误报率")
    for k in [1, 3]:
        grad = consec(grad_raw, k)
        p, r, f1, fpr = metrics(grad, y)
        print(f"渐变单独 k={k}: {p:.3f} {r:.3f} {f1:.3f} {fpr:.3f}")
        dual = grad | sudden
        p, r, f1, fpr = metrics(dual, y)
        print(f"双分支 k={k}+突变: {p:.3f} {r:.3f} {f1:.3f} {fpr:.3f}")
    p, r, f1, fpr = metrics(sudden, y)
    print(f"突变单独: {p:.3f} {r:.3f} {f1:.3f} {fpr:.3f}")
