# -*- coding: utf-8 -*-
"""t8 G6 CTRL 事后评测（核定标签版）：复用 G1 四臂分数在 INTERP/EXTRAP 区域子集评测（0新训练）。
标签用 label_correction/corrected_labels.npz（复核核定）；old/old_late 保留历史对照。
full/no 用 E3 npz（按机组行序映射）；scale/shift 用 G1 npz（units/wt 键映射）。
限制：E3 未归档验证分数 → full/no CTRL 工作点不可复算，仅排序指标。"""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G6_unseen_conditions"
AUD = "/root/autodl-tmp/logs_results/g6_condition_audit"
UNITS = [11, 14, 15, 20]
SEEDS = [42, 123, 456, 789, 2024]

lab = np.load(f"{OUT}/label_correction/corrected_labels.npz")
Y, YL = lab["y"], lab["yl"]
OLD, OLD_LATE = lab["old"], lab["old_late"]
UNITS_ARR, WT_ARR = lab["units"], lab["wt"]
wc = np.load(f"{AUD}/windows_cond.npz")["test"]
mk = np.load(f"{AUD}/g6_split_masks.npz")
key2row = {(int(UNITS_ARR[i]), int(WT_ARR[i])): i for i in range(len(UNITS_ARR))}
assert len(key2row) == len(UNITS_ARR)

def region_metrics(scores, y, yl, reg, thr=None):
    s = scores[reg]; yr = y[reg]; ylr = yl[reg]
    out = {"n_region": int(reg.sum()), "n_anom": int(yr.sum()), "n_healthy": int((~yr).sum()),
           "auc_late": float(roc_auc_score(ylr, s)) if len(np.unique(ylr)) > 1 else 0.0,
           "auc_full": float(roc_auc_score(yr, s)) if len(np.unique(yr)) > 1 else 0.0,
           "pr_auc_full": float(average_precision_score(yr, s)) if len(np.unique(yr)) > 1 else 0.0}
    if thr is not None:
        pred = (s > thr).astype(int)
        out["f1"] = float(f1_score(yr, pred, zero_division=0))
        out["precision"] = float(precision_score(yr, pred, zero_division=0))
        out["fpr"] = float(np.mean(s[~yr] > thr)) if (~yr).sum() > 0 else 0.0
        out["threshold_value"] = float(thr)
    return out

result = {"label_version": "corrected_20261218", "groups": {}}
for G in ["INTERP", "EXTRAP"]:
    reg_all = mk[f"{G}_test_region"]
    result["groups"][G] = {}
    for arm in ["full", "nofilm", "scale", "shift"]:
        result["groups"][G][arm] = {}
        for s in SEEDS:
            if arm in ("full", "nofilm"):
                tag = "D_film" if arm == "full" else "A_none"
                z = np.load(f"{OUT}/ctrl_e3_npz/raw_scores_{tag}_seed{s}.npz")
                scores = np.concatenate([z[f"scores_{u}"] for u in UNITS])
                y_e3 = np.concatenate([z[f"labels_{u}"] for u in UNITS]).astype(bool)
                assert np.array_equal(y_e3, OLD), f"E3 {tag} s{s} 标签与old不一致"
                reg = np.concatenate([reg_all[np.where(UNITS_ARR == u)[0]] for u in UNITS])
                assert len(reg) == len(scores)
                rec = region_metrics(scores, Y, YL, reg, thr=None)
                rec["old_history"] = region_metrics(scores, OLD, OLD_LATE, reg, thr=None)
                rec["workpoint_note"] = "E3未归档验证分数，工作点不可复算（仅排序指标）"
                result["groups"][G][arm][str(s)] = rec
            else:
                gp = f"{ROOT}/G1_film_branch/raw_scores/g1_{arm}_s{s}.npz"
                if not os.path.exists(gp):
                    result["groups"][G][arm][str(s)] = {"status": "diverged_no_scores",
                                                        "note": "G1该种子发散无npz（shift s42），CTRL对应种子缺"}
                    continue
                z = np.load(gp)
                assert np.array_equal(z["units"], UNITS_ARR) and np.array_equal(z["wt"], WT_ARR)
                assert np.array_equal(z["y"].astype(bool), OLD) and np.array_equal(z["yl"].astype(bool), OLD_LATE)
                scores = z["scores"]
                reg = np.array([reg_all[key2row[(int(u), int(t))]] for u, t in zip(z["units"], z["wt"])])
                thr = float(np.percentile(z["val_scores"], 99))
                rec = region_metrics(scores, Y, YL, reg, thr=thr)
                rec["old_history"] = region_metrics(scores, OLD, OLD_LATE, reg, thr=thr)
                result["groups"][G][arm][str(s)] = rec
        v = np.array([result["groups"][G][arm][str(s)]["auc_late"] for s in SEEDS
                      if "auc_late" in result["groups"][G][arm][str(s)]])
        result["groups"][G][arm]["summary_auc_late"] = {"mean": float(v.mean()) if len(v) else None,
                                                        "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                                                        "n_available": int(len(v))}
# 兼容 g6_stats 读取路径：顶层 INTERP/EXTRAP
result["INTERP"] = result["groups"]["INTERP"]
result["EXTRAP"] = result["groups"]["EXTRAP"]
json.dump(result, open(f"{OUT}/summary/g6_ctrl_eval.json", "w"), ensure_ascii=False, indent=1)
print("saved g6_ctrl_eval.json (核定标签)")
for G in ["INTERP", "EXTRAP"]:
    for arm in ["full", "nofilm", "scale", "shift"]:
        print(G, arm, "auc_late_mean=%.4f" % result[G][arm]["summary_auc_late"]["mean"])
print("CTRL_EVAL_DONE")
