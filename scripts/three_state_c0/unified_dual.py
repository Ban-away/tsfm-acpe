# -*- coding: utf-8 -*-
"""统一单管线双判据——正确口径：所有校准仅用validation健康段(无test泄漏)。
统一: max聚合 / 验证P99 / paper5_full(AUC_late)。输入val_sq/test_sq/y/yl。"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def persist_mask(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m

def consec(pred, k):
    if k == 1: return pred
    return np.array([pred[i:i+k].all() for i in range(len(pred)-k+1)]+[False]*(k-1))

def wp_metrics(pred, y):
    tp=(pred&y).sum(); fp=(pred&~y).sum(); fn=(~pred&y).sum()
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0
    f1=2*p*r/(p+r) if p+r else 0; fpr=fp/(~y).sum() if (~y).sum() else 0
    return p, r, f1, fpr

def unified_eval(val_sq, test_sq, y, yl, k_grad=3, k_sudden=2, n_spatial=3, use_late=True):
    y = np.asarray(y).astype(bool); yl = np.asarray(yl).astype(bool)
    val_sq = np.asarray(val_sq); test_sq = np.asarray(test_sq)
    # ===== 所有校准仅用 validation 健康段 (val_sq 全健康) =====
    val_grad = val_sq.max(axis=1)
    mu = val_sq.mean(axis=0)
    cov = np.cov(val_sq.T) + np.eye(val_sq.shape[1])*1e-6
    inv = np.linalg.inv(cov)
    ew, V = np.linalg.eigh(cov)
    inv_sqrt = V @ np.diag(1.0/np.sqrt(ew)) @ V.T
    # 白化 (协方差来自validation)
    val_white = np.sqrt(np.einsum('ij,jk,ik->i', val_sq-mu, inv, val_sq-mu))
    test_white = np.sqrt(np.einsum('ij,jk,ik->i', test_sq-mu, inv, test_sq-mu))
    test_white_ch = (test_sq - mu) @ inv_sqrt
    val_white_ch = (val_sq - mu) @ inv_sqrt
    # 统一阈值: 验证P99
    thr_grad = np.percentile(val_grad, 99)
    thr_white = np.percentile(val_white, 99)
    ch_thr = np.percentile(val_white_ch, 99, axis=0)  # validation白化逐通道P99(尺度一致)
    # 渐变判据
    grad_score = test_sq.max(axis=1)
    grad_alarm = consec(grad_score > thr_grad, k_grad)
    white_grad = consec(test_white > thr_white, k_grad)
    # 突变判据 (validation校准的白化逐通道)
    high = test_white_ch > ch_thr
    sudden_alarm = persist_mask(high, k_sudden) | (high.sum(axis=1) >= n_spatial)
    dual_alarm = grad_alarm | sudden_alarm
    white_dual = white_grad | sudden_alarm
    # paper5_full (渐变用AUC_late, 突变用AUC_full)
    _lab = yl if use_late else y
    auc_late = roc_auc_score(_lab, grad_score) if len(np.unique(_lab))>1 else 0
    pr_full = average_precision_score(y, grad_score)
    auc_late_w = roc_auc_score(_lab, test_white) if len(np.unique(_lab))>1 else 0
    pr_full_w = average_precision_score(y, test_white)
    def comp(alarm, auc_l, pr_f):
        p,r,f1,fpr = wp_metrics(alarm, y)
        return {"paper5_full": round((f1+pr_f+auc_l+p+(1-fpr))/5,4),
                "f1":round(f1,4),"precision":round(p,4),"recall":round(r,4),"fpr":round(fpr,4)}
    return {
        "grad_only": comp(grad_alarm, auc_late, pr_full),
        "dual": comp(dual_alarm, auc_late, pr_full),
        "white_grad": comp(white_grad, auc_late_w, pr_full_w),
        "white_dual": comp(white_dual, auc_late_w, pr_full_w),
        "auc_late": round(auc_late,4), "auc_late_white": round(auc_late_w,4),
        "calibration": "validation_only_no_leakage",
    }

if __name__ == "__main__":
    import sys, json
    d = np.load(sys.argv[1], allow_pickle=True)
    res = unified_eval(d["val_sq"], d["test_sq"], d["y"], d["yl"])
    print(json.dumps(res, ensure_ascii=False, indent=2))
