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
def wp(pred, y):
    tp=(pred&y).sum(); fp=(pred&~y).sum(); fn=(~pred&y).sum()
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    f1=2*p*r/(p+r) if p+r else 0; fpr=fp/(~y).sum() if (~y).sum() else 0
    return p,r,f1,fpr
for tag,name in [("diag_skab_s42","SKAB"),("diag_fdi_s42","FDI")]:
    d=np.load(f"{RES}/p0_unified_{tag}.npz",allow_pickle=True)
    sq=d["sq_channel"]; y=d["y"]; yl=d["yl"]; scores=d["scores"]
    thr=np.percentile(scores[~y],99)
    ch_thr=np.percentile(sq[~y],99,axis=0); high=sq>ch_thr
    auc_l=roc_auc_score(yl,scores) if len(np.unique(yl))>1 else 0
    pr_f=average_precision_score(y,scores)
    grad3=consec(scores>=thr,3)
    print(f"\n=== {name} 判据调优 (渐变k=3固定, 突变=持续k OR 空间nch) ===")
    print("持续k 空间nch | 精确 召回 F1 误报 | 综合")
    best=(-1,None)
    for k in [1,2,3,4]:
        pm=persist_mask(high,k)
        for nch in [2,3,4,5]:
            sudden=pm|(high.sum(axis=1)>=nch)
            dual=grad3|sudden
            p,r,f1,fpr=wp(dual,y)
            comp=(f1+pr_f+auc_l+p+(1-fpr))/5
            if comp>best[0]: best=(comp,(k,nch,p,r,f1,fpr))
            if k in [2,3] and nch in [2,3,4]:
                print(f"k={k} nch={nch}: {p:.3f} {r:.3f} {f1:.3f} {fpr:.3f} | {comp:.3f}")
    k,nch,p,r,f1,fpr=best[1]
    print(f">>> 最优: 持续k={k} 空间nch={nch} 综合{best[0]:.3f} (精确{p:.3f}/召回{r:.3f}/F1{f1:.3f}/误报{fpr:.3f})")
