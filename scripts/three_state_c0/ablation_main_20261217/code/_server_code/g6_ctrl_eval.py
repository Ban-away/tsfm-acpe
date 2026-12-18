# -*- coding: utf-8 -*-
"""t8 G6 CTRL 事后评测：复用 G1 四臂模型分数在 INTERP/EXTRAP 区域子集上评测（0新训练）。
full/no 用 E3 npz（按机组行序映射区域掩码）；scale/shift 用 G1 npz（units/wt 键映射）。
限制：E3 未归档验证分数 → full/no 的 CTRL 工作点指标(F1/FPR@P99)不可复算，仅排序指标；
scale/shift 有 val_scores → 工作点可算。如实标注。"""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G6_unseen_conditions"
AUD = "/root/autodl-tmp/logs_results/g6_condition_audit"
UNITS = [11, 14, 15, 20]
SEEDS = [42, 123, 456, 789, 2024]

wc = np.load(f"{AUD}/windows_cond.npz")["test"]   # (33692,9): unit,t_end,alt,Mach,TRA,T2,y,yl,...
mk = np.load(f"{AUD}/g6_split_masks.npz")
key2row = {(int(wc[i, 0]), int(wc[i, 1])): i for i in range(len(wc))}
assert len(key2row) == len(wc), "windows_cond (unit,t_end) 键不唯一"

def region_metrics(scores, y, yl, reg, thr=None):
    s = scores[reg]; yr = y[reg]; ylr = yl[reg]
    out = {"n_region": int(reg.sum()),
           "auc_late": float(roc_auc_score(ylr, s)) if len(np.unique(ylr)) > 1 else 0.0,
           "auc_full": float(roc_auc_score(yr, s)) if len(np.unique(yr)) > 1 else 0.0,
           "pr_auc_full": float(average_precision_score(yr, s)) if len(np.unique(yr)) > 1 else 0.0}
    if thr is not None:
        pred = (s > thr).astype(int)
        out["f1"] = float(f1_score(yr, pred, zero_division=0))
        out["precision"] = float(precision_score(yr, pred, zero_division=0))
        out["fpr"] = float(np.mean(s[yr == 0] > thr)) if (yr == 0).sum() > 0 else 0.0
        out["threshold_value"] = float(thr)
    return out

result = {}
for G in ["INTERP", "EXTRAP"]:
    reg_all = mk[f"{G}_test_region"]
    result[G] = {}
    for arm in ["full", "nofilm", "scale", "shift"]:
        result[G][arm] = {}
        for s in SEEDS:
            if arm in ("full", "nofilm"):
                tag = "D_film" if arm == "full" else "A_none"
                z = np.load(f"{OUT}/ctrl_e3_npz/raw_scores_{tag}_seed{s}.npz")
                scores = np.concatenate([z[f"scores_{u}"] for u in UNITS])
                y = np.concatenate([z[f"labels_{u}"] for u in UNITS]).astype(bool)
                # E3 无 yl/val_scores：yl 用 windows_cond 第7列（与标签交叉核对）
                yl = wc[:, 7].astype(bool)
                assert np.array_equal(y, wc[:, 6].astype(bool)), f"E3 {tag} s{s} 标签与windows_cond不一致"
                # 按机组行序映射：windows_cond 中该机组行序 = E3 窗序（同 stride60 升序）
                reg = np.concatenate([reg_all[np.where(wc[:, 0] == u)[0]] for u in UNITS])
                assert len(reg) == len(scores)
                result[G][arm][str(s)] = region_metrics(scores, y, yl, reg, thr=None)
                result[G][arm][str(s)]["workpoint_note"] = "E3未归档验证分数，工作点不可复算（仅排序指标）"
            else:
                z = np.load(f"{ROOT}/G1_film_branch/raw_scores/g1_{arm}_s{s}.npz")
                scores = z["scores"]; y = z["y"].astype(bool); yl = z["yl"].astype(bool)
                assert np.array_equal(yl, wc[:, 7].astype(bool)), f"G1 {arm} s{s} yl与windows_cond不一致"
                reg = np.array([reg_all[key2row[(int(u), int(t))] for u, t in zip(z["units"], z["wt"])])
                thr = float(np.percentile(z["val_scores"], 99))
                result[G][arm][str(s)] = region_metrics(scores, y, yl, reg, thr=thr)
    # 汇总
    for arm in result[G]:
        v = np.array([result[G][arm][str(s)]["auc_late"] for s in SEEDS])
        result[G][arm]["summary_auc_late"] = {"mean": float(v.mean()), "std_ddof1": float(v.std(ddof=1))}
json.dump(result, open(f"{OUT}/summary/g6_ctrl_eval.json", "w"), ensure_ascii=False, indent=1)
print("saved g6_ctrl_eval.json")
for G in result:
    for arm in ["full", "nofilm", "scale", "shift"]:
        print(G, arm, "auc_late_mean=%.4f" % result[G][arm]["summary_auc_late"]["mean"])
print("CTRL_EVAL_DONE")
