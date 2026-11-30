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
    ch_thr=np.percentile(sq[~y],99,axis=0); high=sq>ch_thr
    sudden=persist_mask(high,2)|(high.sum(axis=1)>=3)
    auc_l=roc_auc_score(yl,scores) if len(np.unique(yl))>1 else 0
    pr_f=average_precision_score(y,scores)
    print(f"\n=== {name} 阈值效应 (AUC_late={auc_l:.3f} PR_full={pr_f:.3f}) ===")
    print("阈值 | 渐变k3 F1/误报/综合 | 双分支 F1/误报/综合")
    for pv in [90,95,97,99]:
        thr=np.percentile(scores[~y],pv)
        g=consec(scores>=thr,3); dual=g|sudden
        pg,rg,fg,fprg=wp(g,y); pd,rd,fd,fprd=wp(dual,y)
        cg=(fg+pr_f+auc_l+pg+(1-fprg))/5; cd=(fd+pr_f+auc_l+pd+(1-fprd))/5
        print(f"P{pv}: 渐变 {fg:.3f}/{fprg:.3f}/{cg:.3f} | 双分支 {fd:.3f}/{fprd:.3f}/{cd:.3f}")
