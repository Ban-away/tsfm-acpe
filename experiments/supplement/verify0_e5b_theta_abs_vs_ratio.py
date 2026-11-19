#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify0_e5b_theta_abs_vs_ratio.py  (zero-GPU, 只读本地 JSON)

目的
----
E5b θ 基座裁决（THETA_DOMINATED, n=11）里同时用到两个量：
  A. 绝对 θ 与注入检出的秩相关（脚本字段 spearman_rho_theta_inject）
  B. θ/p99_pure 的组内离散（ratio_dispersion_max_over_min）
前几轮叙述把二者混称「θ/p99 越高越塌缩」。本脚本把两个候选解释变量分开检验，
判定哪个才是塌缩的解释变量、哪个只能作可比性筛查。

预注册判读（本脚本自身口径，运行前写定）
  EXPLAIN_ABS_THETA : |rho_abs| >= 0.6 且 p < 0.05，同时 |rho_ratio| < 0.6 或 p >= 0.05
  EXPLAIN_RATIO     : 反向成立
  BOTH / NEITHER    : 其余

输入：verify0_e5b_theta_basis_n11.json（本目录）
输出：verify0_e5b_theta_abs_vs_ratio.json
"""
import json
import os
from itertools import combinations

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "verify0_e5b_theta_basis_n11.json")
OUT = os.path.join(os.path.dirname(os.path.abspath(SRC)),
                   "verify0_e5b_theta_abs_vs_ratio.json")


def corr(x, y):
    rs, ps = spearmanr(x, y)
    rp, pp = pearsonr(x, y)
    return {"spearman_rho": round(float(rs), 4), "spearman_p": round(float(ps), 4),
            "pearson_r": round(float(rp), 4), "pearson_p": round(float(pp), 4)}


def step_separation(theta, inj):
    """枚举 θ 切点，找低 θ 组最小 inject 仍严格高于高 θ 组最大 inject 的区间。"""
    best = None
    vals = sorted(set(theta))
    cuts = [(a + b) / 2 for a, b in zip(vals[:-1], vals[1:])]
    for cut in cuts:
        lo = [i for t, i in zip(theta, inj) if t < cut]
        hi = [i for t, i in zip(theta, inj) if t >= cut]
        gap = min(lo) - max(hi)
        if gap > 0 and (best is None or gap > best["gap"]):
            best = {"theta_cut": round(cut, 3), "n_low": len(lo), "n_high": len(hi),
                    "min_inject_low": round(min(lo), 4), "max_inject_high": round(max(hi), 4),
                    "gap": round(gap, 4), "separated": True}
    return best


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    rows = d["rows"]
    theta = [r["theta"] for r in rows]
    ratio = [r["ratio"] for r in rows]
    inj = [r["inject_mean"] for r in rows]

    res = {
        "purpose": "E5b 塌缩解释变量分离：绝对 θ vs θ/p99_pure",
        "generated_by": "verify0_e5b_theta_abs_vs_ratio.py (zero-GPU)",
        "input": "verify0_e5b_theta_basis_n11.json",
        "n_runs": len(rows),
        "global": {
            "abs_theta_vs_inject": corr(theta, inj),
            "ratio_vs_inject": corr(ratio, inj),
            "theta_range": [round(min(theta), 4), round(max(theta), 4)],
            "ratio_range": [round(min(ratio), 4), round(max(ratio), 4)],
            "step_separation_abs_theta": step_separation(theta, inj),
        },
        "per_arm": {},
        "discriminating_runs": [],
        "criteria_roles": {
            "role_comparability": "θ/p99 组内离散 >3× 仅表示「跨臂绝对阈值不可直接比」，是筛查规则，不是塌缩机制",
            "role_explanation": "塌缩（inject < 0.6）的解释变量按本轮统计判读见 verdict",
        },
    }

    for arm in ("m0", "m1", "m2"):
        sub = [r for r in rows if r["arm"] == arm]
        if len(sub) < 3:
            continue
        t = [r["theta"] for r in sub]
        ra = [r["ratio"] for r in sub]
        iv = [r["inject_mean"] for r in sub]
        res["per_arm"][arm] = {
            "n": len(sub),
            "abs_theta_vs_inject": corr(t, iv),
            "ratio_vs_inject": corr(ra, iv) if len(set(ra)) > 1 else None,
            "inject_vals": [round(v, 4) for v in iv],
            "inject_range": [round(min(iv), 4), round(max(iv), 4)],
        }

    # 判别性 run：ratio 排名高但不塌缩（或反之）的样本
    order = sorted(rows, key=lambda r: -r["ratio"])
    for rank, r in enumerate(order, 1):
        if r["inject_mean"] >= 0.85 and rank <= 3:
            res["discriminating_runs"].append({
                "arm": r["arm"], "seed": r["seed"],
                "ratio": round(r["ratio"], 4), "ratio_rank_desc": rank,
                "theta": round(r["theta"], 4), "inject_mean": round(r["inject_mean"], 4),
                "note": "θ/p99 排名靠前但注入检出完好 → ratio 非充分条件",
            })
    for rank, r in enumerate(sorted(rows, key=lambda r: r["theta"]), 1):
        if r["inject_mean"] < 0.6 and rank <= 3:
            res["discriminating_runs"].append({
                "arm": r["arm"], "seed": r["seed"],
                "theta": round(r["theta"], 4), "theta_rank_asc": rank,
                "ratio": round(r["ratio"], 4), "inject_mean": round(r["inject_mean"], 4),
                "note": "θ 绝对值最低组却检出最差 → 与 ratio 判读方向相反",
            })

    a = res["global"]["abs_theta_vs_inject"]
    b = res["global"]["ratio_vs_inject"]
    abs_ok = abs(a["spearman_rho"]) >= 0.6 and a["spearman_p"] < 0.05
    ratio_ok = abs(b["spearman_rho"]) >= 0.6 and b["spearman_p"] < 0.05
    if abs_ok and not ratio_ok:
        res["verdict"] = "EXPLAIN_ABS_THETA"
    elif ratio_ok and not abs_ok:
        res["verdict"] = "EXPLAIN_RATIO"
    elif abs_ok and ratio_ok:
        res["verdict"] = "BOTH"
    else:
        res["verdict"] = "NEITHER"

    res["caveats"] = [
        "绝对 θ 是分数尺度内量，跨数据集不可比（E5 主集 θ 量级 0.16，E5b 为 43–102）",
        "n=11 且 θ 与臂部分混同（m1 居中），臂间差异与 θ 效应不可完全分离",
        "塌缩判定阈值 inject<0.6 沿用 m2 双峰分界（0.396–0.473 vs 0.870–0.896），非新设",
    ]
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("n=%d" % len(rows))
    print("abs_theta vs inject:", res["global"]["abs_theta_vs_inject"])
    print("ratio     vs inject:", res["global"]["ratio_vs_inject"])
    print("step sep:", res["global"]["step_separation_abs_theta"])
    for k, v in res["per_arm"].items():
        print(k, "n=%d" % v["n"], "abs_rho=%s" % v["abs_theta_vs_inject"]["spearman_rho"],
              "ratio_rho=%s" % (v["ratio_vs_inject"] or {}).get("spearman_rho"),
              "inject_range=%s" % v["inject_range"])
    print("verdict:", res["verdict"])
    print("->", OUT)


if __name__ == "__main__":
    main()
