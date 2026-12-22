# -*- coding: utf-8 -*-
"""P1-A 共同评价模块（总方案§3.4，所有臂共用）。
评分：重构60点各通道MSE取最大；阈值：自身健康验证P99（linear插值，严格>越限）；
全段ROC-AUC（健康vs全部退化）/早段（删晚段）/晚段（健康+早段为负）/全段AP；
综合分=mean(precision,F1,1-FPR,全段AP,晚段AUC)；无正/负例记NA注明分母；
逐机组+机组等权+合并窗口；1%/5%误报约束经验检出率；测试ROC工作点不反用部署阈值。
"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

PERCENTILE_METHOD = "linear"  # np.percentile 默认线性插值，记录在案


def scores_max(sq):
    """sq (n,C,W) 平方误差 → 各通道时间均值(MSE) → 通道最大。"""
    return sq.mean(axis=2).max(axis=1)


def thr_p99(val_scores):
    return float(np.percentile(val_scores, 99, method=PERCENTILE_METHOD))


def _safe_auc(y, s):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    return float(roc_auc_score(y, s))


def _safe_ap(y, s):
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return None
    return float(average_precision_score(y, s))


def confusion(scores, y, thr):
    pred = scores > thr   # 严格大于
    y = np.asarray(y, bool)
    TP = int((pred & y).sum()); FP = int((pred & ~y).sum())
    FN = int((~pred & y).sum()); TN = int((~pred & ~y).sum())
    prec = TP / (TP + FP) if (TP + FP) > 0 else None
    rec = TP / (TP + FN) if (TP + FN) > 0 else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) > 0 else (0.0 if prec is not None and rec is not None else None)
    fpr = FP / (FP + TN) if (FP + TN) > 0 else None
    return {"TP": TP, "FP": FP, "FN": FN, "TN": TN,
            "precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
            "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def aucs_aps(scores, y, yl):
    y = np.asarray(y, bool); yl = np.asarray(yl, bool)
    early_mask = ~yl
    return {"auc_full": _safe_auc(y, scores),
            "auc_early": _safe_auc(y[early_mask], scores[early_mask]),
            "auc_late": _safe_auc(yl, scores),
            "ap_full": _safe_ap(y, scores),
            "n_early_pos": int((y & ~yl).sum()), "n_early_neg": int((~y & ~yl).sum()),
            "n_late_pos": int(yl.sum()), "n_late_neg": int((~yl).sum())}


def composite5(prec, f1, fpr, ap_full, auc_late):
    vals = [prec, f1, (1 - fpr) if fpr is not None else None, ap_full, auc_late]
    if any(v is None for v in vals):
        return None
    return float(sum(vals) / 5)


def detection_at_fpr(val_scores, test_scores, y, budget):
    thr = float(np.percentile(val_scores, 100 * (1 - budget), method=PERCENTILE_METHOD))
    y = np.asarray(y, bool)
    det = float((test_scores[y] > thr).mean()) if y.sum() > 0 else None
    return {"fpr_budget": budget, "threshold": thr, "detection_rate": det, "n_pos": int(y.sum())}


def full_eval(scores, val_scores, y, yl, units, threshold=None):
    """合并窗口评价 + 逐机组 + 机组等权。scores/val_scores 为 max 聚合分数。
    threshold 显式给定时贯穿合并/逐机组/composite5（t22冻结档传源P99，标定档传target dev P99）；
    None 时回退自身验证P99（向后兼容P1-A/B/C）。"""
    thr = float(threshold) if threshold is not None else thr_p99(val_scores)
    cm = confusion(scores, y, thr)
    aa = aucs_aps(scores, y, yl)
    comp = composite5(cm["precision"], cm["f1"], cm["fpr"], aa["ap_full"], aa["auc_late"])
    per_unit = {}
    for u in np.unique(units):
        m = units == u
        cu = confusion(scores[m], y[m], thr)
        au = aucs_aps(scores[m], y[m], yl[m])
        per_unit[str(int(u))] = {"n": int(m.sum()), **cu, **au,
                                 "composite5": composite5(cu["precision"], cu["f1"], cu["fpr"], au["ap_full"], au["auc_late"])}
    # 机组等权（仅对有定义composite的机组）
    uc = [v["composite5"] for v in per_unit.values() if v["composite5"] is not None]
    unit_equal = float(np.mean(uc)) if uc else None
    return {"threshold_p99": thr, "percentile_method": PERCENTILE_METHOD, "strict_greater": True,
            "confusion": cm, **aa, "composite5": comp,
            "per_unit": per_unit, "unit_equal_weight_composite5": unit_equal,
            "n_units_with_composite": len(uc),
            "detection_1pct_fpr": detection_at_fpr(val_scores, scores, y, 0.01),
            "detection_5pct_fpr": detection_at_fpr(val_scores, scores, y, 0.05)}
