#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E5b 阈值基座诊断（零算力，纯读本地 JSON）

目的：判定 E5b（MetroPT-3）三臂的「注入检出」列能否用于臂间比较。
做法：把 7 个 run 的 theta 与 inject_mean 做秩相关/回归，并检查 theta 相对
      该 run 自身测试纯窗 p99 的比值离散度（阈值基座一致性）。

判据（预注册）：
  V1 基座一致性: theta/p99_pure 的 max/min <= 2.0 视为一致；>3.0 视为基座不一致
  V2 theta 支配度: |Spearman rho(theta, inject_mean)| >= 0.7 视为被阈值支配
  V3 臂可分性:   max 臂间均值差 <= 0.5 * 臂内 theta 预测的检出极差 -> 不可分
裁决：
  三者同时触发 -> THETA_DOMINATED（注入列不可用于臂间比较）
  仅 V1 -> BASIS_INCONSISTENT
  否则 -> COMPARABLE

用法：
  python verify0_e5b_theta_basis.py [--dir 结果目录] [--out JSON 路径]
"""
import argparse
import glob
import json
import os
import math
import sys


def spearman(x, y):
    n = len(x)
    def rank(v):
        idx = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def ols(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx <= 0:
        return float("nan"), float("nan"), float("nan")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx
    a = my - b * mx
    syy = sum((b2 - my) ** 2 for b2 in y)
    r2 = (sxy * sxy) / (sxx * syy) if syy > 0 else float("nan")
    return a, b, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项")
    ap.add_argument("--pattern", default="e5_m3_m*.json",
                    help="E5b 用 e5_m3_m*.json；E5 对照请分三次传入或用 --patterns 列表")
    ap.add_argument("--patterns", default="",
                    help="逗号分隔的多组 glob，如 'e5_m0_seed*.json,e5_m1_seed*.json,e5_m2fix_seed*.json'")
    ap.add_argument("--out", default=r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\verify0_e5b_theta_basis.json")
    args = ap.parse_args()

    pats = [p.strip() for p in args.patterns.split(",") if p.strip()] or [args.pattern]
    files = []
    for p in pats:
        files.extend(sorted(glob.glob(os.path.join(args.dir, p))))
    files = sorted(set(files))
    if not files:
        print("NO_INPUT:", pats, "not found in", args.dir)
        return 1

    runs = []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        d["_file"] = os.path.basename(f)
        runs.append(d)

    rows = []
    for d in sorted(runs, key=lambda z: -z["theta"]):
        p99 = d["score_p99_pure"]
        rows.append({
            "arm": d["arm"],
            "seed": d["seed"],
            "theta": round(d["theta"], 4),
            "p99_pure": round(p99, 4),
            "theta_over_p99": round(d["theta"] / p99, 4) if p99 else None,
            "mean_pure": round(d["score_mean_pure"], 4),
            "inject_mean": round(d["inject_mean"], 4),
            "fpr_pure_pct": round(d["fpr_pure"] * 100, 4),
            "fpr_mixed_pct": round(d["fpr_mixed"] * 100, 4),
            "per_channel": d["inject_shift3sigma_det"],
        })

    th = [d["theta"] for d in runs]
    im = [d["inject_mean"] for d in runs]
    ratios = [d["theta"] / d["score_p99_pure"] for d in runs if d["score_p99_pure"]]
    ratio_max, ratio_min = max(ratios), min(ratios)

    rho = spearman(th, im)
    a, b, r2 = ols(th, im)

    # 逐 run 相对 theta 回归的残差（用于识别「θ 之外」的异常 run）
    for row, t in zip(rows, [r["theta"] for r in rows]):
        row["pred_by_theta"] = round(a + b * t, 4)
        row["residual"] = round(row["inject_mean"] - (a + b * t), 4)

    # V3 臂可分性：仅在 n>=3 的臂之间比较（n=1 的 m0 其 theta 本身即离群，
    # 纳入会把「θ 效应」误读为「臂效应」）
    arms = {}
    for d in runs:
        arms.setdefault(d["arm"], []).append(d)
    arm_means = {k: sum(x["inject_mean"] for x in v) / len(v) for k, v in arms.items()}
    within_spread = {}
    for k, v in arms.items():
        if len(v) > 1:
            spread_th = max(x["theta"] for x in v) - min(x["theta"] for x in v)
            within_spread[k] = abs(spread_th * b)
    comparable = [k for k, v in arms.items() if len(v) >= 3]
    if len(comparable) >= 2:
        cm = sorted(arm_means[k] for k in comparable)
        gap_max = cm[-1] - cm[0]
    else:
        gap_max = float("nan")
    pred_spread = max(within_spread.values()) if within_spread else float("nan")
    gap_all = max(arm_means.values()) - min(arm_means.values()) if len(arm_means) > 1 else 0.0

    # 逐臂内 theta-检出单调性
    mono = {}
    for k, v in arms.items():
        if len(v) >= 3:
            mono[k] = round(spearman([x["theta"] for x in v], [x["inject_mean"] for x in v]), 4)

    v1 = ratio_max / ratio_min > 3.0
    v2 = abs(rho) >= 0.70
    v3 = (pred_spread > 0) and (not math.isnan(gap_max)) and (gap_max <= 0.5 * pred_spread)

    if v1 and v2 and v3:
        verdict = "THETA_DOMINATED"
    elif v1:
        verdict = "BASIS_INCONSISTENT"
    else:
        verdict = "COMPARABLE"

    out = {
        "n_runs": len(runs),
        "rows": rows,
        "theta_range": [round(min(th), 4), round(max(th), 4)],
        "theta_over_p99_range": [round(ratio_min, 4), round(ratio_max, 4)],
        "theta_over_p99_spread_x": round(ratio_max / ratio_min, 3),
        "spearman_theta_inject": round(rho, 4),
        "ols": {"intercept": round(a, 4), "slope_per_unit_theta": round(b, 6),
                "slope_per_10_theta": round(b * 10, 4), "r2": round(r2, 4)},
        "arm_means_inject": {k: round(v, 4) for k, v in arm_means.items()},
        "arm_n": {k: len(v) for k, v in arms.items()},
        "within_arm_theta_predicted_spread": {k: round(v, 4) for k, v in within_spread.items()},
        "max_arm_gap_comparable": round(gap_max, 4),
        "max_arm_gap_all": round(gap_all, 4),
        "within_arm_spearman": mono,
        "criteria": {
            "V1_basis_ratio_gt3": v1,
            "V2_abs_spearman_ge0.70": v2,
            "V3_arm_gap_within_half_predicted_spread": v3,
        },
        "verdict": verdict,
        "caveat": "m0 仅 s42 单种子且 theta 为其余 run 的 1.6-2.3 倍，其检出差基本可由 theta 回归解释"
                  "（见 rows.residual），不得读作『无条件臂检出低』的独立证据；臂间绝对 theta 不可比"
                  "（各臂分数尺度差约 9x），此处只主张『theta 与注入检出强共变、阈值基座跨 run 不一致』，不主张因果。",
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: out[k] for k in
                      ["n_runs", "theta_range", "theta_over_p99_range", "theta_over_p99_spread_x",
                       "spearman_theta_inject", "ols", "arm_means_inject", "arm_n",
                       "within_arm_theta_predicted_spread", "max_arm_gap_comparable",
                       "max_arm_gap_all", "within_arm_spearman",
                       "criteria", "verdict"]}, ensure_ascii=False, indent=2))
    print("\n逐 run 残差（inject_mean - theta回归预测）：")
    for r in rows:
        print(f"  {r['arm']} s{r['seed']:<4} theta={r['theta']:7.2f} inject={r['inject_mean']:.3f} "
              f"pred={r['pred_by_theta']:.3f} residual={r['residual']:+.3f}")
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
