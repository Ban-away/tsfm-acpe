# -*- coding: utf-8 -*-
"""verify0_ad_compare.py — DS02 A 臂 (无FiLM) vs D 臂 (FiLM) cond 归一化对照裁决 (纯本地 CPU 只读)

输入: 本地 F_混合工况专项/{e3_A_none_seed{42,123}{,_cond}.json,
      raw_scores_A_none_seed{42,123}{,_cond}.npz, e3_D_film_seed42{,_cond}.json,
      raw_scores_D_film_seed42{,_cond}.npz}
输出: verify0_ad_compare.json (同目录)
裁决: A 臂 cond 相对基线的退化幅度与 D 臂对照:
  A 崩≈D → 3x3 硬分箱 cond 归一化伪影(与 FiLM 无关);
  A 稳 → FiLM 依赖全局偏置, 假说改写。
红线: 单 seed 描述性证据, 不上升为机组级结论; 不跨机组合并 AUC 作为结论口径。
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = "."
UNITS = (11, 14, 15, 20)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return {u: (d[f"scores_{u}"].astype(float), d[f"labels_{u}"].astype(bool)) for u in UNITS}


def q(arr, p):
    return float(np.quantile(arr, p)) if len(arr) else None


def analyze_pair(base_tag, cond_tag, arm_label):
    g = load_npz(f"raw_scores_{base_tag}.npz")
    c = load_npz(f"raw_scores_{cond_tag}.npz")
    out = {"arm": arm_label, "base_tag": base_tag, "cond_tag": cond_tag, "units": {}}
    for u in UNITS:
        gs, gl = g[u]; cs, cl = c[u]
        neg_g, neg_c = gs[~gl], cs[~cl]
        row = {
            "n": int(len(gs)), "n_pos": int(gl.sum()),
            "auc_global": round(roc_auc_score(gl, gs), 4),
            "auc_cond": round(roc_auc_score(cl, cs), 4),
            "neg_P90_ratio": round(q(neg_c, .9) / max(q(neg_g, .9), 1e-9), 3),
            "neg_P99_ratio": round(q(neg_c, .99) / max(q(neg_g, .99), 1e-9), 3),
        }
        row["delta_auc"] = round(row["auc_cond"] - row["auc_global"], 4)
        out["units"][str(u)] = row
    auc_g = [out["units"][str(u)]["auc_global"] for u in UNITS]
    auc_c = [out["units"][str(u)]["auc_cond"] for u in UNITS]
    out["auc_eq_global"] = round(float(np.mean(auc_g)), 4)
    out["auc_eq_cond"] = round(float(np.mean(auc_c)), 4)
    out["delta_auc_eq"] = round(out["auc_eq_cond"] - out["auc_eq_global"], 4)
    out["n_units_degraded"] = int(sum(1 for u in UNITS if out["units"][str(u)]["delta_auc"] < 0))
    return out


def json_summary(fname):
    d = json.load(open(fname, encoding="utf-8"))
    bm = d["best_metrics"]
    return {
        "composite_8": round(d["best_composite"], 4),
        "auc_full": round(bm["auc_full"], 4),
        "auc_late": round(bm["auc_late"], 4),
        "f1": round(bm["f1"], 4),
        "rec": round(bm["rec"], 4),
    }


result = {
    "meta": {
        "what": "DS02 arm A (no FiLM) vs arm D (FiLM): cond-norm degradation cross-arm verdict",
        "inputs": [
            "e3_A_none_seed42{,_cond}.json", "e3_A_none_seed123{,_cond}.json",
            "e3_D_film_seed42{,_cond}.json",
            "raw_scores_{A_none_seed42,A_none_seed123,D_film_seed42}{,_cond}.npz",
        ],
        "caveat": "single/dual seed, descriptive only; not a unit-level conclusion",
        "date": "2026-11-12",
    },
    "summary": {}, "perunit": {},
}

# JSON 汇总口径 (阈值法, 含综合分)
for tag, f in [
    ("A_s42_base", "e3_A_none_seed42.json"), ("A_s42_cond", "e3_A_none_seed42_cond.json"),
    ("A_s123_base", "e3_A_none_seed123.json"), ("A_s123_cond", "e3_A_none_seed123_cond.json"),
    ("D_s42_base", "e3_D_film_seed42.json"), ("D_s42_cond", "e3_D_film_seed42_cond.json"),
]:
    result["summary"][tag] = json_summary(f)

for tag_pair in [("A_s42", "A_none_seed42", "A_none_seed42_cond"),
                 ("A_s123", "A_none_seed123", "A_none_seed123_cond"),
                 ("D_s42", "D_film_seed42", "D_film_seed42_cond")]:
    name, b, c = tag_pair
    result["perunit"][name] = analyze_pair(b, c, name.split("_")[0])

# 裁决
a42 = result["perunit"]["A_s42"]; a123 = result["perunit"]["A_s123"]; d42 = result["perunit"]["D_s42"]
d_auc_full = result["summary"]["D_s42_cond"]["auc_full"] - result["summary"]["D_s42_base"]["auc_full"]
a42_full = result["summary"]["A_s42_cond"]["auc_full"] - result["summary"]["A_s42_base"]["auc_full"]
a123_full = result["summary"]["A_s123_cond"]["auc_full"] - result["summary"]["A_s123_base"]["auc_full"]
a_mean = (a42_full + a123_full) / 2
result["verdict"] = {
    "delta_auc_full": {"A_s42": round(a42_full, 4), "A_s123": round(a123_full, 4),
                       "A_mean": round(a_mean, 4), "D_s42": round(d_auc_full, 4)},
    "tail_explosion_A": {u: a42["units"][u]["neg_P99_ratio"] for u in map(str, UNITS)},
    "interpretation": None,
}

if a_mean < d_auc_full * 0.5 and a_mean < -0.05:
    result["verdict"]["interpretation"] = (
        "A_arm_degrades_clearly: cond normalization damage is NOT FiLM-specific -> "
        "3x3 hard-binned cond normalization artifact on DS02 sparse occupancy; "
        "hypothesis 'FiLM depends on global bias' REJECTED in its strong form")
elif a_mean > -0.03:
    result["verdict"]["interpretation"] = (
        "A_arm_stable: degradation is FiLM-specific -> FiLM relies on global bias; "
        "hypothesis CONFIRMED")
else:
    result["verdict"]["interpretation"] = (
        "intermediate: partial artifact, partial FiLM-specific effect; needs more seeds")

with open(f"{HERE}/verify0_ad_compare.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps({"verdict": result["verdict"],
                  "summary": result["summary"],
                  "auc_eq": {k: (v["auc_eq_global"], v["auc_eq_cond"], v["delta_auc_eq"],
                                 v["n_units_degraded"]) for k, v in result["perunit"].items()}},
                 ensure_ascii=False, indent=1))
