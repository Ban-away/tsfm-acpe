import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
RES = "/root/autodl-tmp/code/runs/full_validation"
def persist_mask(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
def consec(pred, k):
    if k==1: return pred
    return np.array([pred[i:i+k].all() for i in range(len(pred)-k+1)]+[False]*(k-1))
def wp(pred,y):
    tp=(pred&y).sum();fp=(pred&~y).sum();fn=(~pred&y).sum()
    p=tp/(tp+fp) if tp+fp else 0;r=tp/(tp+fn) if tp+fn else 0
    f1=2*p*r/(p+r) if p+r else 0;fpr=fp/(~y).sum() if (~y).sum() else 0
    return p,r,f1,fpr
def dual_eval(score, sq, y, yl, label):
    auc=roc_auc_score(y,score); pr=average_precision_score(y,score)
    auc_l=roc_auc_score(yl,score) if len(np.unique(yl))>1 else 0
    ch_thr=np.percentile(sq[~y],99,axis=0); high=sq>ch_thr
    sudden=persist_mask(high,2)|(high.sum(axis=1)>=3)
    thr=np.percentile(score[~y],95)
    dual=consec(score>=thr,3)|sudden
    p,r,f1,fpr=wp(dual,y)
    comp=(f1+pr+auc_l+p+(1-fpr))/5
    print(f"{label}: AUC={auc:.3f} PR={pr:.3f} | 双分支F1={f1:.3f} 误报={fpr:.3f} 综合={comp:.3f}")
    return comp
for tag,name in [("diag_skab_s42","SKAB"),("diag_fdi_s42","FDI")]:
    d=np.load(f"{RES}/p0_unified_{tag}.npz",allow_pickle=True)
    sq=d["sq_channel"]; y=d["y"]; yl=d["yl"]; raw=d["scores"]
    X0=sq[~y]; X1=sq[y]
    print(f"\n=== {name} 阶段二特征变换对比 ===")
    dual_eval(raw, sq, y, yl, "原始max")
    # Mahalanobis
    mu=X0.mean(0); cov=np.cov(X0.T)+np.eye(X0.shape[1])*1e-6; inv=np.linalg.inv(cov)
    diff=sq-mu; ms=np.sqrt(np.einsum('ij,jk,ik->i',diff,inv,diff))
    dual_eval(ms, sq, y, yl, "Mahalanobis")
    # LDA故障方向(监督)
    lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    lda.fit(sq,y); lda_score=lda.decision_function(sq)
    dual_eval(lda_score, sq, y, yl, "LDA故障方向(监督)")
    # PCA低方差投影(无监督): 投影到健康方差最小的成分
    cov0=np.cov(X0.T); w,V=np.linalg.eigh(cov0)
    # 取最小几个特征值方向
    for ncomp in [1,3]:
        proj=V[:,:ncomp]; pc_score=np.linalg.norm((sq-mu)@proj,axis=1)
        dual_eval(pc_score, sq, y, yl, f"PCA低方差{ncomp}维")
    # 鲁棒逐通道z-score (中位数/MAD)
    med=np.median(X0,axis=0); mad=np.median(np.abs(X0-med),axis=0)*1.4826+1e-6
    rz=((sq-med)/mad).max(axis=1)
    dual_eval(rz, sq, y, yl, "鲁棒z-score(max)")
