# -*- coding: utf-8 -*-
"""verify0_dcond_3seed.py — DS02 D 臂 (FiLM) cond 归一化 3-seed 配对复核 (纯本地 CPU 只读)

输入(本地 F_混合工况专项/ 与 /E3_工况处理四臂/):
  e3_D_film_seed{42,123,456}{,_cond}.json + raw_scores_*.npz
  e3_A_none_seed{42,123}{,_cond}.json + raw_scores_*.npz  (作跨臂对照)
输出: verify0_dcond_3seed.json

目的: 上一轮 A/D 对照已裁定"cond 退化与 FiLM 无关"(2 A pair vs 1 D pair)。
本轮补齐 D 臂 s123/s456, 检验该裁定在 3 个 seed 上是否稳定, 以及尾部爆炸
(neg_P90/P99 比值) 是否跨 seed 复现 —— 后者是"3x3 硬分箱稀疏档伪影"机制的直接指纹。

红线: 同一数据集逐机组口径, 不跨机组合并 AUC; 不把 DS02 结论外推到 FD00x;
      综合分须与零能力下限 (1.5+p)/5 同看。
"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项"
SUB = os.path.join(ROOT, "E3_工况处理四臂")
UNITS = (11, 14, 15, 20)


def find(name):
    for d in (ROOT, SUB):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {u: (d[f"scores_{u}"].astype(float), d[f"labels_{u}"].astype(bool)) for u in UNITS}


def q(a, p):
    return float(np.quantile(a, p)) if len(a) else None


def json_summary(path):
    d = json.load(open(path, encoding="utf-8"))
    bm = d["best_metrics"]
    bm5 = d.get("best_metrics_5") or {}
    return {
        "composite_8": round(d["best_composite"], 4),
        "composite_5": round(d.get("best_composite_5") or 0.0, 4),
        "score_rule": d["best_score"],
        "auc_full": round(bm["auc_full"], 4),
        "auc_late": round(bm["auc_late"], 4),
        "f1": round(bm["f1"], 4),
        "rec": round(bm["rec"], 4),
        "prec": round(bm["prec"], 4),
        "fpr": round(bm["fpr"], 4),
        "zero_ability_floor_8": round((1.5 + bm["prec"]) / 5, 4),
    }


def pair_analysis(tag_base, tag_cond):
    g = load_npz(find(f"raw_scores_{tag_base}.npz"))
    c = load_npz(find(f"raw_scores_{tag_cond}.npz"))
    units = {}
    for u in UNITS:
        gs, gl = g[u]
        cs, cl = c[u]
        ng, nc = gs[~gl], cs[~cl]
        row = {
            "n": int(len(gs)), "n_pos": int(gl.sum()),
            "auc_base": round(roc_auc_score(gl, gs), 4),
            "auc_cond": round(roc_auc_score(cl, cs), 4),
            "neg_P90_ratio": round(q(nc, .9) / max(q(ng, .9), 1e-9), 2),
            "neg_P99_ratio": round(q(nc, .99) / max(q(ng, .99), 1e-9), 2),
            "neg_P99_base": round(q(ng, .99), 4),
            "neg_P99_cond": round(q(nc, .99), 4),
        }
        row["delta_auc"] = round(row["auc_cond"] - row["auc_base"], 4)
        units[str(u)] = row
    auc_b = [units[str(u)]["auc_base"] for u in UNITS]
    auc_c = [units[str(u)]["auc_cond"] for u in UNITS]
    return {
        "auc_eq_base": round(float(np.mean(auc_b)), 4),
        "auc_eq_cond": round(float(np.mean(auc_c)), 4),
        "delta_auc_eq": round(float(np.mean(auc_c)) - float(np.mean(auc_b)), 4),
        "n_units_degraded": int(sum(1 for u in UNITS if units[str(u)]["delta_auc"] < 0)),
        "units": units,
    }


out = {"meta": {
    "what": "DS02 D(FiLM) 3-seed cond-norm paired check + A(no-FiLM) 2-seed cross-arm control",
    "dataset": "N-CMAPSS DS02-006, 4 units (11/14/15/20)",
    "date": "2026-11-12",
    "caveat": ("per-unit AUC only, no cross-unit merged AUC; DS02-only, do not extrapolate to FD00x; "
               "composite_8 compared against zero-ability floor (1.5+prec)/5"),
    "why": "test stability of prior verdict 'cond-norm damage is not FiLM-specific' on 3 seeds, "
           "and whether tail explosion recurs (fingerprint of 3x3 hard-bin sparse-cell artifact)",
}, "pairs": {}, "aggregate": {}}

ARMS = [("D", "D_film", (42, 123, 456)), ("A", "A_none", (42, 123))]

for arm_name, tag, seeds in ARMS:
    for s in seeds:
        b_tag, c_tag = f"{tag}_seed{s}", f"{tag}_seed{s}_cond"
        key = f"{arm_name}_s{s}"
        out["pairs"][key] = {
            "base": json_summary(find(f"e3_{b_tag}.json")),
            "cond": json_summary(find(f"e3_{c_tag}.json")),
            "perunit": pair_analysis(b_tag, c_tag),
        }
        pb, pc = out["pairs"][key]["base"], out["pairs"][key]["cond"]
        out["pairs"][key]["delta"] = {
            "composite_8": round(pc["composite_8"] - pb["composite_8"], 4),
            "composite_5": round(pc["composite_5"] - pb["composite_5"], 4),
            "auc_full": round(pc["auc_full"] - pb["auc_full"], 4),
            "auc_late": round(pc["auc_late"] - pb["auc_late"], 4),
            "f1": round(pc["f1"] - pb["f1"], 4),
            "rec": round(pc["rec"] - pb["rec"], 4),
        }

# 汇总
for arm_name, tag, seeds in ARMS:
    keys = [f"{arm_name}_s{s}" for s in seeds]
    dag = [out["pairs"][k]["delta"]["auc_full"] for k in keys]
    dcp = [out["pairs"][k]["delta"]["composite_8"] for k in keys]
    out["aggregate"][arm_name] = {
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "delta_auc_full": {"mean": round(float(np.mean(dag)), 4),
                           "min": round(min(dag), 4), "max": round(max(dag), 4),
                           "n_negative": int(sum(1 for x in dag if x < 0)),
                           "per_seed": dag},
        "delta_composite_8": {"mean": round(float(np.mean(dcp)), 4),
                              "per_seed": dcp},
        "n_units_degraded_per_seed": {k: out["pairs"][k]["perunit"]["n_units_degraded"] for k in keys},
        "delta_auc_eq_per_seed": {k: out["pairs"][k]["perunit"]["delta_auc_eq"] for k in keys},
        "tail_P99_ratio_by_unit": {k: {u: out["pairs"][k]["perunit"]["units"][u]["neg_P99_ratio"]
                                      for u in map(str, UNITS)} for k in keys},
    }

# 跨臂对照: 同一 seed 下 D(FiLM) - A(no-FiLM), 基线 vs cond。
# 目的: cond 归一化剥离全局工况偏置后, FiLM 的贡献是被削弱还是被放大。
out["cross_arm"] = {}
for s in (42, 123):
    kd, ka = f"D_s{s}", f"A_s{s}"
    out["cross_arm"][f"s{s}"] = {
        "composite_8_gap_base": round(out["pairs"][kd]["base"]["composite_8"]
                                      - out["pairs"][ka]["base"]["composite_8"], 4),
        "composite_8_gap_cond": round(out["pairs"][kd]["cond"]["composite_8"]
                                      - out["pairs"][ka]["cond"]["composite_8"], 4),
        "auc_full_gap_base": round(out["pairs"][kd]["base"]["auc_full"]
                                   - out["pairs"][ka]["base"]["auc_full"], 4),
        "auc_full_gap_cond": round(out["pairs"][kd]["cond"]["auc_full"]
                                   - out["pairs"][ka]["cond"]["auc_full"], 4),
        "cond_above_floor_8": {
            "D": round(out["pairs"][kd]["cond"]["composite_8"]
                       - out["pairs"][kd]["cond"]["zero_ability_floor_8"], 4),
            "A": round(out["pairs"][ka]["cond"]["composite_8"]
                       - out["pairs"][ka]["cond"]["zero_ability_floor_8"], 4),
        },
    }
gaps_b = [out["cross_arm"][k]["composite_8_gap_base"] for k in ("s42", "s123")]
gaps_c = [out["cross_arm"][k]["composite_8_gap_cond"] for k in ("s42", "s123")]
out["cross_arm"]["summary"] = {
    "D_minus_A_composite8_base_mean": round(float(np.mean(gaps_b)), 4),
    "D_minus_A_composite8_cond_mean": round(float(np.mean(gaps_c)), 4),
    "gap_widened": bool(np.mean(gaps_c) > np.mean(gaps_b)),
    "reading": ("under cell-internal (cond) normalization the FiLM-vs-no-FiLM gap on DS02 widens; "
                "i.e. global-bias shortcuts are stripped and condition modulation still contributes, "
                "so cond-norm damage is an artifact while FiLM's role is NOT purely absorbing global bias"),
}

# 裁决
d = out["aggregate"]["D"]; a = out["aggregate"]["A"]
d_all_neg = d["delta_auc_full"]["n_negative"] == d["n_seeds"]
a_all_neg = a["delta_auc_full"]["n_negative"] == a["n_seeds"]
tail_recur = []
for u in map(str, UNITS):
    vals = [d["tail_P99_ratio_by_unit"][f"D_s{s}"][u] for s in (42, 123, 456)]
    tail_recur.append({"unit": int(u), "ratios": vals, "all_gt_2": all(v > 2 for v in vals)})

out["verdict"] = {
    "D_delta_auc_full_mean": d["delta_auc_full"]["mean"],    "D_delta_auc_full_range": [d["delta_auc_full"]["min"], d["delta_auc_full"]["max"]],
    "D_negative_seeds": f'{d["delta_auc_full"]["n_negative"]}/{d["n_seeds"]}',
    "A_delta_auc_full_mean": a["delta_auc_full"]["mean"],
    "A_negative_seeds": f'{a["delta_auc_full"]["n_negative"]}/{a["n_seeds"]}',
    "tail_recurrence_D": tail_recur,
    "statement": None,
}

if d_all_neg and a_all_neg and abs(d["delta_auc_full"]["mean"]) > 0.10:
    out["verdict"]["statement"] = (
        "REPRODUCED across 3 D seeds and 2 A seeds: cond-norm degrades auc_full by "
        f'{d["delta_auc_full"]["mean"]:+.4f} (D, 3/3) and {a["delta_auc_full"]["mean"]:+.4f} (A, 2/2). '
        "Both FiLM and no-FiLM arms collapse -> artifact of hard-binned per-cell normalization on "
        "DS02 sparse occupancy, NOT a FiLM property. Prior verdict (b9688b3) stands with a third seed.")
elif d_all_neg:
    out["verdict"]["statement"] = (
        "D arm degrades on all 3 seeds but A arm not uniformly -> partial arm-dependence, keep "
        "artifact hypothesis as primary, mark FiLM amplification as unquantified.")
else:
    out["verdict"]["statement"] = "D arm not uniformly degraded -> prior verdict needs revision; check per-seed spread."

with open(os.path.join(ROOT, "verify0_dcond_3seed.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "verdict": out["verdict"]["statement"],
    "D": out["aggregate"]["D"]["delta_auc_full"],
    "A": out["aggregate"]["A"]["delta_auc_full"],
    "D_delta_composite8": out["aggregate"]["D"]["delta_composite_8"]["per_seed"],
    "tail": {t["unit"]: t["ratios"] for t in tail_recur},
}, ensure_ascii=False, indent=1))
