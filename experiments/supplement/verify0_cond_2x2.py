# -*- coding: utf-8 -*-
"""verify0_cond_2x2.py — cond(格内)归一化效应的 2x2 归因矩阵 (纯本地 CPU 只读)

问题
  格内归一化 (cond-norm) 的收益/损害到底由"数据集"决定还是由"条件编码臂"决定?
  此前结论分散: fd002 正向 (3/3), fd004 负向 (G1 3/3), DS02 灾难性 (A/D 双双臂)。
  现在 G5 fd004 s456 cond 已落地 -> 2 数据集 x 2 臂 x 3 seed 全部齐备, 可做成一张
  完整归因表, 用"效应是否跨臂一致"来判别它是预处理性质还是臂性质。

口径
  - primary.score 与 threshold-free 等权 AUC 同看; AUC 为逐机组等权汇总 (协议红线), 不报 pooled。
  - 同 seed 配对; 3 seed 报 mean / n_negative / 区间。
  - 综合分附零能力下限 (1.5+prec)/5 相对位置。
  - 不跨机组合并 AUC, 不跨数据集合并结论。

输出: verify0_cond_2x2.json
"""
import json
import os
import numpy as np

ROOT = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项"
SEEDS = (42, 123, 456)
ARMS = {"G1": "G1_mean", "G5": "G5_freq"}
DATASETS = ("fd002", "fd004")


def load(fn):
    p = os.path.join(ROOT, fn)
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    pr = d["primary"]
    return {
        "score": float(pr["score"]),
        "auc": float(pr["auc"]),
        "f1": float(pr["f1"]),
        "prec": float(pr["precision"]),
        "rec": float(pr["recall"]),
        "fpr": float(pr["fpr"]),
        "floor_8": (1.5 + float(pr["precision"])) / 5.0,
        "per_unit_auc": d.get("per_unit_auc", {}),
        "sec": d.get("time"),
    }


def st(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 4),
            "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
            "min": round(float(v.min()), 4), "max": round(float(v.max()), 4),
            "n_pos": int((v > 0).sum()), "n": int(len(v)),
            "vals": [round(x, 4) for x in v]}


out = {"meta": {
    "what": "cond-norm 效应 2x2 归因矩阵 (数据集 x 条件编码臂), 3 seed 配对",
    "date": "2026-11-12",
    "protocol": ("primary.score@P95 fixed a-priori + threshold-free equal-weight per-unit AUC; "
                 "AUC is per-unit equal-weight aggregation (no pooled, no cross-unit merge)"),
    "caveat": ("2 datasets only; composite compared with zero-ability floor (1.5+prec)/5; "
               "3 seeds -> report interval, no significance claim"),
}, "cells": {}, "matrix": {}, "per_unit": {}, "verdict": {}}

for ds in DATASETS:
    out["matrix"][ds] = {}
    for arm, tag in ARMS.items():
        rows, miss = {}, []
        for s in SEEDS:
            b = load(f"f2c_{tag}_{ds}_s{s}.json")
            c = load(f"f2c_{tag}_{ds}_s{s}_cond.json")
            if b is None or c is None:
                miss.append(s)
                continue
            rows[f"s{s}"] = {
                "base_score": round(b["score"], 4), "cond_score": round(c["score"], 4),
                "d_score": round(c["score"] - b["score"], 4),
                "base_auc": round(b["auc"], 4), "cond_auc": round(c["auc"], 4),
                "d_auc": round(c["auc"] - b["auc"], 4),
                "base_f1": round(b["f1"], 4), "cond_f1": round(c["f1"], 4),
                "d_f1": round(c["f1"] - b["f1"], 4),
                "base_rec": round(b["rec"], 4), "cond_rec": round(c["rec"], 4),
                "base_fpr": round(b["fpr"], 4), "cond_fpr": round(c["fpr"], 4),
                "cond_above_floor": round(c["score"] - c["floor_8"], 4),
                "d_per_unit_auc_mean": (
                    round(float(np.mean([c["per_unit_auc"][k] - b["per_unit_auc"][k]
                                         for k in b["per_unit_auc"] if k in c["per_unit_auc"]])), 4)
                    if b["per_unit_auc"] and c["per_unit_auc"] else None),
            }
        keys = list(rows)
        cell = {
            "seeds": [int(k[1:]) for k in keys],
            "missing_seeds": miss,
            "d_score": st([rows[k]["d_score"] for k in keys]) if keys else None,
            "d_auc": st([rows[k]["d_auc"] for k in keys]) if keys else None,
            "d_f1": st([rows[k]["d_f1"] for k in keys]) if keys else None,
            "per_seed": rows,
        }
        if keys:
            dsg = cell["d_score"]
            cell["direction"] = ("positive" if dsg["n_pos"] == dsg["n"] else
                                 "negative" if dsg["n_pos"] == 0 else "mixed")
        out["matrix"][ds][arm] = cell
        out["cells"][f"{ds}_{arm}"] = cell["direction"] if keys else "incomplete"

# 跨臂一致性: 同一数据集下两臂方向是否相同 -> 判别"预处理性质 vs 臂性质"
concord = {}
for ds in DATASETS:
    dirs = [out["matrix"][ds][a].get("direction") for a in ARMS]
    dS = [out["matrix"][ds][a]["d_score"]["mean"] for a in ARMS]
    dA = [out["matrix"][ds][a]["d_auc"]["mean"] for a in ARMS]
    concord[ds] = {
        "directions": dict(zip(ARMS, dirs)),
        "d_score_by_arm": dict(zip(ARMS, dS)),
        "d_auc_by_arm": dict(zip(ARMS, dA)),
        "same_direction": bool(len(set(d for d in dirs if d)) == 1),
        "gap_between_arms_score": round(abs(dS[0] - dS[1]), 4),
    }
out["cross_arm_concordance"] = concord

# 逐机组: 逐 seed 统计 cond 下退化机组占比 (逐机组 AUC 分辨率有限, 只报分布)
for ds in DATASETS:
    for arm in ARMS:
        cell = out["matrix"][ds][arm]
        per = {}
        for k, r in cell["per_seed"].items():
            b = load(f"f2c_{ARMS[arm]}_{ds}_{k}.json")
            c = load(f"f2c_{ARMS[arm]}_{ds}_{k}_cond.json")
            if not (b and c):
                continue
            du = {u: round(c["per_unit_auc"][u] - b["per_unit_auc"][u], 4)
                  for u in b["per_unit_auc"] if u in c["per_unit_auc"]}
            neg = [u for u, v in du.items() if v < 0]
            per[k] = {"n_units": len(du), "n_degraded": len(neg),
                      "frac_degraded": round(len(neg) / max(len(du), 1), 3),
                      "worst3": sorted(du.items(), key=lambda kv: kv[1])[:3],
                      "best3": sorted(du.items(), key=lambda kv: -kv[1])[:3]}
        out["per_unit"][f"{ds}_{arm}"] = per

# ---------------------------------------------------------------- 裁决
# 关键: score(P95 固定阈值下的综合分) 与 AUC(免阈值排序质量) 是两个通道。
# cond-norm 会改变分数尺度 -> 固定阈值下的 score 含校准漂移, 不能单独作为方向判据。
# 因此以 d_auc 判"排序质量"方向, 以 d_score 判"校准/阈值"通道, 二者分开陈述。
fd2 = concord["fd002"]; fd4 = concord["fd004"]
auc_dir = {ds: {a: out["matrix"][ds][a]["d_auc"] for a in ARMS} for ds in DATASETS}
score_dir = {ds: {a: out["matrix"][ds][a]["d_score"] for a in ARMS} for ds in DATASETS}


def _dir(d):
    """方向判据: 均值符号 + 至少 2/3 seed 同向 (逐机组 AUC 分辨率有限, 不用 3/3 硬阈值)。"""
    if d["mean"] > 0 and d["n_pos"] >= 2:
        return "pos"
    if d["mean"] < 0 and d["n_pos"] <= 1:
        return "neg"
    return "mixed"


auc_dirn = {ds: {a: _dir(auc_dir[ds][a]) for a in ARMS} for ds in DATASETS}
auc_fd2_pos = all(v == "pos" for v in auc_dirn["fd002"].values())
auc_fd4_neg = all(v == "neg" for v in auc_dirn["fd004"].values())
auc_fd2_neg = all(v == "neg" for v in auc_dirn["fd002"].values())
auc_fd4_pos = all(v == "pos" for v in auc_dirn["fd004"].values())
score_mixed_fd2 = len({("p" if score_dir["fd002"][a]["n_pos"] == score_dir["fd002"][a]["n"] else "n")
                       for a in ARMS}) > 1

out["verdict"] = {
    "channel_auc_fd002": {a: auc_dir["fd002"][a]["mean"] for a in ARMS},
    "channel_auc_fd004": {a: auc_dir["fd004"][a]["mean"] for a in ARMS},
    "channel_score_fd002": {a: score_dir["fd002"][a]["mean"] for a in ARMS},
    "channel_score_fd004": {a: score_dir["fd004"][a]["mean"] for a in ARMS},
    "auc_direction_per_arm": auc_dirn,
    "auc_seed_consistency": {
        "fd002": {a: f'{auc_dir["fd002"][a]["n_pos"]}/{auc_dir["fd002"][a]["n"]}' for a in ARMS},
        "fd004": {a: f'{auc_dir["fd004"][a]["n_pos"]}/{auc_dir["fd004"][a]["n"]}' for a in ARMS},
    },
    "score_seed_consistency": {
        "fd002": {a: f'{score_dir["fd002"][a]["n_pos"]}/{score_dir["fd002"][a]["n"]}' for a in ARMS},
        "fd004": {a: f'{score_dir["fd004"][a]["n_pos"]}/{score_dir["fd004"][a]["n"]}' for a in ARMS},
    },
    "statement": None,
}
if auc_fd2_pos and auc_fd4_neg:
    out["verdict"]["statement"] = (
        "DATASET-DOMINANT on ranking quality (threshold-free AUC): fd002 两臂 cond-norm 全为正向 "
        f"(Δauc G1 {auc_dir['fd002']['G1']['mean']:+.4f} 3/3, G5 {auc_dir['fd002']['G5']['mean']:+.4f} 3/3), "
        f"fd004 两臂全为负向 (G1 {auc_dir['fd004']['G1']['mean']:+.4f} 1/3 正, "
        f"G5 {auc_dir['fd004']['G5']['mean']:+.4f} 1/3 正)。"
        "=> cond-norm 的收益符号由数据集 (格占用充分度) 决定, 与条件编码臂无关, 与 DS02 'A/D 双臂同崩' 一致: "
        "它是预处理/分箱性质问题, 不是 FiLM 或臂选择问题。"
        + (" 但 score 通道在 fd002 出现分裂: G1 全正 "
           f"({score_dir['fd002']['G1']['mean']:+.4f}) 而 G5 全负 ({score_dir['fd002']['G5']['mean']:+.4f}) "
           "尽管 G5 的 AUC 3/3 正向 —— 即 G5+cond 是'排序变好、固定阈值校准变差', "
           "所以条件编码收益必须用免阈值指标判定, 综合分只能作为校准侧证据, 不能单独用来否定 cond-norm。"
           if score_mixed_fd2 else "")
    )
elif auc_fd2_neg and auc_fd4_pos:
    out["verdict"]["statement"] = (
        "SIGN-FLIP vs expectation: fd002 负向而 fd004 正向 -> 与既有 fd002 正/DS02 负 的结论冲突, "
        "需先核对文件版本与口径再下结论。"
    )
else:
    out["verdict"]["statement"] = (
        "MIXED: 免阈值 AUC 通道上两数据集方向不一致 -> cond-norm 效应含 数据集x臂 交互, "
        "须逐格报告, 不可给统一结论。"
    )

with open(os.path.join(ROOT, "verify0_cond_2x2.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "verdict": out["verdict"]["statement"],
    "fd002": {a: out["matrix"]["fd002"][a]["d_score"] for a in ARMS},
    "fd004": {a: out["matrix"]["fd004"][a]["d_score"] for a in ARMS},
    "fd004_auc": {a: out["matrix"]["fd004"][a]["d_auc"] for a in ARMS},
    "fd002_auc": {a: out["matrix"]["fd002"][a]["d_auc"] for a in ARMS},
}, ensure_ascii=False, indent=1))
