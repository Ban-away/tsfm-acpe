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
def mahal_score(sq, healthy):
    mu = healthy.mean(axis=0)
    cov = np.cov(healthy.T) + np.eye(healthy.shape[1])*1e-6
    inv = np.linalg.inv(cov)
    diff = sq - mu
    return np.sqrt(np.einsum('ij,jk,ik->i', diff, inv, diff))
for tag,name in [("diag_skab_s42","SKAB"),("diag_fdi_s42","FDI")]:
    d=np.load(f"{RES}/p0_unified_{tag}.npz",allow_pickle=True)
    sq=d["sq_channel"]; y=d["y"]; yl=d["yl"]; raw=d["scores"]
    healthy=sq[~y]
    ms=mahal_score(sq,healthy)
    print(f"\n=== {name} Mahalanobis白化探路 ===")
    # 排序能力对比
    auc_raw=roc_auc_score(y,raw); auc_m=roc_auc_score(y,ms)
    pr_raw=average_precision_score(y,raw); pr_m=average_precision_score(y,ms)
    auc_l_raw=roc_auc_score(yl,raw) if len(np.unique(yl))>1 else 0
    auc_l_m=roc_auc_score(yl,ms) if len(np.unique(yl))>1 else 0
    print(f"排序: raw AUC_full={auc_raw:.3f}/PR={pr_raw:.3f}/AUC_late={auc_l_raw:.3f}")
    print(f"      白化 AUC_full={auc_m:.3f}/PR={pr_m:.3f}/AUC_late={auc_l_m:.3f}")
    # 白化分数的双分支
    ch_thr=np.percentile(sq[~y],99,axis=0); high=sq>ch_thr
    sudden=persist_mask(high,2)|(high.sum(axis=1)>=3)
    print("阈值 | 白化渐变k3 F1/误报/综合 | 白化+突变 F1/误报/综合")
    for pv in [95,99]:
        thr=np.percentile(ms[~y],pv)
        g=consec(ms>=thr,3); dual=g|sudden
        pg,rg,fg,fprg=wp(g,y); pd,rd,fd,fprd=wp(dual,y)
        cg=(fg+pr_m+auc_l_m+pg+(1-fprg))/5; cd=(fd+pr_m+auc_l_m+pd+(1-fprd))/5
        print(f"P{pv}: 白化渐变 {fg:.3f}/{fprg:.3f}/{cg:.3f} | 白化+突变 {fd:.3f}/{fprd:.3f}/{cd:.3f}")
