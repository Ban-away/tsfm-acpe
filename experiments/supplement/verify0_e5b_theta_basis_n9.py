#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify0_e5b_theta_basis_n9.py  (zero-GPU)

背景
----
E5b(MetroPT-3) 的 THETA_DOMINATED 裁决由 verify0_e5b_theta_basis.py 在
2026-11-18 05:54 以 n=7 做成（当时 m0 只有 seed42）。06:57 落盘的
e5_m3_m0_seed123/456.json 未纳入。本轮把 m0 补齐为 3 seed，全样本 n=9
重新拟合，核对三个已引数字是否仍成立：

  1) rho(theta, inject_mean) = -0.893  (n=7)
  2) R^2 = 0.727
  3) theta/p99 离散 8.94x，臂内 m2 3.38x
  4) 臂差 m1-m2 = 0.076 < 噪声 0.097

判据（沿用 R1-R4 预注册）：rho 显著为负 且 离散 >3x 且 臂差 < 噪声
  -> THETA_DOMINATED 维持；任一翻转 -> 需重审。
"""
import argparse
import glob
import json
import math
import os
import statistics as st

ARMS = ["m0", "m1", "m2"]


def spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else float("nan")


def linfit(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    a0 = my - b * mx
    ss_tot = sum((c - my) ** 2 for c in y)
    ss_res = sum((c - (a0 + b * z)) ** 2 for z, c in zip(x, y))
    return a0, b, 1 - ss_res / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--out", default="verify0_e5b_theta_basis_n9.json")
    a = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "e5_m3_*.json"))):
        j = json.load(open(p))
        arm, seed = j["arm"], int(j["seed"])
        if arm not in ARMS:
            continue
        rows.append({
            "arm": arm, "seed": seed,
            "theta": j["theta"],
            "p99_pure": j["score_p99_pure"],
            "ratio": j["theta"] / j["score_p99_pure"],
            "mean_pure": j["score_mean_pure"],
            "inject_mean": j["inject_mean"],
            "fpr_pure_pct": 100 * j["fpr_pure"],
            "fpr_mixed_pct": 100 * j["fpr_mixed"],
        })
    rows.sort(key=lambda r: (r["arm"], r["seed"]))
    th = [r["theta"] for r in rows]
    inj = [r["inject_mean"] for r in rows]

    rho_s = spearman(th, inj)
    rho_p = pearson(th, inj)
    a0, b, r2 = linfit(th, inj)

    ratios = sorted(r["ratio"] for r in rows)
    disp = ratios[-1] / ratios[0]

    per_arm = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        r_inj = [r["inject_mean"] for r in sub]
        r_th = [r["theta"] for r in sub]
        rat = sorted(r["ratio"] for r in sub)
        per_arm[arm] = {
            "n": len(sub),
            "theta": [round(v, 4) for v in r_th],
            "theta_mean": round(st.mean(r_th), 4),
            "inject_mean_vals": [round(v, 4) for v in r_inj],
            "inject_mean": round(st.mean(r_inj), 4),
            "inject_sd_ddof0": round(st.pstdev(r_inj), 4) if len(r_inj) > 1 else None,
            "within_arm_rho": (round(spearman(r_th, r_inj), 4) if len(sub) > 2 else None),
            "ratio_min": round(rat[0], 4),
            "ratio_max": round(rat[-1], 4),
        }

    # 臂差 vs 噪声（池化 sd，两臂等权 -> 用合并标准差）
    def pooled(a1, a2):
        s1, n1 = per_arm[a1]["inject_sd_ddof0"], per_arm[a1]["n"]
        s2, n2 = per_arm[a2]["inject_sd_ddof0"], per_arm[a2]["n"]
        if s1 is None or s2 is None:
            return None
        return math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))

    noise_12 = pooled("m1", "m2")
    gap_12 = per_arm["m1"]["inject_mean"] - per_arm["m2"]["inject_mean"] if "m2" in per_arm else None

    verdict = {
        "THETA_DOMINATED": (
            rho_s <= -0.6 and disp > 3.0 and noise_12 is not None and abs(gap_12) < noise_12
        ),
    }
    out = {
        "purpose": "E5b theta 基座裁决 n=9 复核（补 m0 seed123/456）",
        "generated_by": "verify0_e5b_theta_basis_n9.py (zero-GPU)",
        "n_runs": len(rows),
        "rows": rows,
        "global": {
            "spearman_rho_theta_inject": round(rho_s, 4),
            "pearson_r": round(rho_p, 4),
            "r2_linear": round(r2, 4),
            "slope": round(b, 6),
            "intercept": round(a0, 4),
            "ratio_dispersion_max_over_min": round(disp, 3),
        },
        "per_arm": per_arm,
        "arm_gap": {
            "m1_minus_m2": round(gap_12, 4) if gap_12 is not None else None,
            "pooled_noise": round(noise_12, 4) if noise_12 is not None else None,
            "gap_lt_noise": (abs(gap_12) < noise_12) if (gap_12 is not None and noise_12) else None,
        },
        "verdict": "THETA_DOMINATED" if verdict["THETA_DOMINATED"] else "REVIEW_NEEDED",
        "criteria": {
            "rho_le_-0.6": rho_s <= -0.6,
            "dispersion_gt_3x": disp > 3.0,
            "gap_lt_noise": (abs(gap_12) < noise_12) if (gap_12 is not None and noise_12) else None,
        },
    }
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("n_runs", "global", "arm_gap", "verdict", "criteria")},
                     ensure_ascii=False, indent=2))
    for arm in ARMS:
        if arm in per_arm:
            p = per_arm[arm]
            print(arm, "n=%d theta=%s inject=%.4f sd=%.4f rho=%s ratio=[%.3f,%.3f]" % (
                p["n"], p["theta"], p["inject_mean"], p["inject_sd_ddof0"] or -1,
                p["within_arm_rho"], p["ratio_min"], p["ratio_max"]))
    print("->", a.out)


if __name__ == "__main__":
    main()
