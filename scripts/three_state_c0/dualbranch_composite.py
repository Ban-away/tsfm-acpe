import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
RES = "/root/autodl-tmp/code/runs/full_validation"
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
def wp_metrics(pred, y):
    tp = (pred & y).sum(); fp = (pred & ~y).sum(); fn = (~pred & y).sum()
    prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0; fpr = fp/(~y).sum() if (~y).sum() else 0
    return prec, rec, f1, fpr
results = {}
for tag, name in [("diag_skab_s42", "SKAB"), ("diag_fdi_s42", "FDI")]:
    d = np.load(f"{RES}/p0_unified_{tag}.npz", allow_pickle=True)
    sq = d["sq_channel"]; y = d["y"]; yl = d["yl"]; scores = d["scores"]
    thr = np.percentile(scores[~y], 99)
    ch_thr = np.percentile(sq[~y], 99, axis=0)
    high = sq > ch_thr
    sudden = persist_mask(high, 2) | (high.sum(axis=1) >= 3)
    auc_late = roc_auc_score(yl, scores) if len(np.unique(yl)) > 1 else 0
    pr_full = average_precision_score(y, scores)
    print(f"\n=== {name} 连续分数: AUC_late={auc_late:.3f} PR-AUC_full={pr_full:.3f} ===")
    print("分支 | 精确率 召回 F1 误报率 | paper5_full综合")
    for k in [1, 3]:
        grad = consec(scores >= thr, k)
        for label, alarm in [("渐变单独", grad), ("双分支", grad | sudden)]:
            p, r, f1, fpr = wp_metrics(alarm, y)
            comp = (f1 + pr_full + auc_late + p + (1-fpr))/5
            print(f"k={k} {label}: {p:.3f} {r:.3f} {f1:.3f} {fpr:.3f} | {comp:.3f}")
            results[f"{name}_k{k}_{label}"] = {"prec": round(p,4), "rec": round(r,4), "f1": round(f1,4), "fpr": round(fpr,4), "paper5_full": round(comp,4), "auc_late": round(auc_late,4), "pr_auc_full": round(pr_full,4)}
import json
json.dump(results, open(f"{RES}/dualbranch_composite.json", "w"), ensure_ascii=False, indent=2)
print("\n已存 dualbranch_composite.json")
