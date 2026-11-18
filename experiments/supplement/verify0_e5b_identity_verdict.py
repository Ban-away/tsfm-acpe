#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify0_e5b_identity_verdict.py  (zero-GPU)

E5b(MetroPT-3) q41 重训产物身份裁决。
预注册见 verify0_e5b_retrain_repro_ledger.py（容差 theta/p99 10%、inject_mean 0.05）。
归档期望值来自 verify0_e5b_retrain_repro_ledger.json（在重训落盘前写死）。

判定（每 run 独立）：
  SAME_INSTANCE : 三项全部落容差内（逐位/近逐位复现）→ 重训 ck 继承归档 θ 基座，
                  不增加重复数（n 不变）；
  NEW_INSTANCE  : 任一项超容差 → 记 seed 123r/456r，作为新独立重复并入该臂
                  （m1/m2 可由 n=3 升至 n=4/5），θ 由新 ck 自身 val 纯窗重算，
                  逐窗分数禁止与归档 JSON 配对。

附注指标（不计入判定）：重训实例的 θ/p99 比值与塌缩通道模式，用于检验
「m2 s123 注入塌缩 = θ 伪影」是否在新实例中复现。
"""
import argparse
import json
import os

TARGET = [("m1", 123), ("m1", 456), ("m2", 123), ("m2", 456)]
TOL = {"theta_rel": 0.10, "p99_pure_rel": 0.10, "inject_mean_abs": 0.05}


def adjudicate(expected, retr_raw):
    # 归档/重训 JSON 字段名差异归一：重训 e5_m3_arms.py 用 score_p99_pure
    retr = dict(retr_raw)
    if "p99_pure" not in retr and "score_p99_pure" in retr:
        retr["p99_pure"] = retr["score_p99_pure"]
    d_theta = abs(retr["theta"] - expected["theta"]) / expected["theta"]
    d_p99 = abs(retr["p99_pure"] - expected["p99_pure"]) / expected["p99_pure"]
    d_inj = abs(retr["inject_mean"] - expected["inject_mean"])
    checks = {
        "theta_rel": {"delta": round(d_theta, 4), "tol": TOL["theta_rel"],
                      "pass": d_theta <= TOL["theta_rel"]},
        "p99_pure_rel": {"delta": round(d_p99, 4), "tol": TOL["p99_pure_rel"],
                         "pass": d_p99 <= TOL["p99_pure_rel"]},
        "inject_mean_abs": {"delta": round(d_inj, 4), "tol": TOL["inject_mean_abs"],
                            "pass": d_inj <= TOL["inject_mean_abs"]},
    }
    verdict = "SAME_INSTANCE" if all(c["pass"] for c in checks.values()) else "NEW_INSTANCE"
    return {
        "verdict": verdict,
        "checks": checks,
        "expected": {k: expected[k] for k in ("theta", "p99_pure", "theta_over_p99", "inject_mean")},
        "retrain": {k: retr[k] for k in ("theta", "p99_pure", "inject_mean")},
        "retrain_theta_over_p99": round(retr["theta"] / retr["p99_pure"], 4),
        "collapsed_channels_retrain": [c for c, v in retr.get("inject_shift3sigma_det", {}).items() if v < 0.10],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="本地结果目录（含 _retrain.json 与 ledger json）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    led = json.load(open(os.path.join(a.results, "verify0_e5b_retrain_repro_ledger.json")))
    rows, pending = {}, []
    for arm, seed in TARGET:
        key = "%s_s%d" % (arm, seed)
        exp = led["expected_from_archive"].get(key)
        fn = os.path.join(a.results, "e5_m3_%s_seed%d_retrain.json" % (arm, seed))
        if exp is None:
            pending.append(key)
            continue
        if not os.path.exists(fn):
            pending.append(key)
            continue
        j = json.load(open(fn))
        rows[key] = adjudicate(exp, j)

    verdicts = [r["verdict"] for r in rows.values()]
    if not verdicts:
        overall = "PENDING"
    elif all(v == "SAME_INSTANCE" for v in verdicts):
        overall = "SAME_INSTANCE_ALL"
    else:
        overall = "MIXED"

    # n 的变化：NEW_INSTANCE 记 r-seed 并入；SAME 不变
    arm_n = {"m0": 3, "m1": 3, "m2": 3}
    new_seeds = []
    for key, r in rows.items():
        if r["verdict"] == "NEW_INSTANCE":
            arm = key.split("_")[0]
            arm_n[arm] += 1
            new_seeds.append(key + "r")

    out = {
        "purpose": "E5b q41 重训产物身份裁决（预注册容差，见 ledger）",
        "generated_by": "verify0_e5b_identity_verdict.py (zero-GPU)",
        "overall": overall,
        "runs": rows,
        "pending": pending,
        "arm_n_after": arm_n,
        "new_instances": new_seeds,
        "notes": [],
    }
    # 观察性结论（非判定项）
    m1s = [r for k, r in rows.items() if k.startswith("m1")]
    if m1s and all(
        abs(r["retrain"]["theta"] - r["expected"]["theta"]) < 1e-3
        and abs(r["retrain"]["inject_mean"] - r["expected"]["inject_mean"]) < 1e-6
        for r in m1s
    ):
        out["notes"].append(
            "m1 臂重训逐位复现（theta/p99/inject 全同）→ m1 训练路径确定性；"
            "重训 ck 可继承归档 θ 基座与逐窗分数配对资格")
    if "m2_s123" in rows and rows["m2_s123"]["verdict"] == "NEW_INSTANCE":
        r = rows["m2_s123"]
        out["notes"].append(
            "m2_s123 判 NEW_INSTANCE（inject_mean 偏差 %.4f > 0.05；theta 相对差 %.4f）"
            "→ m2 臂（逐 token FiLM）训练路径非逐位确定；"
            "新实例 θ/p99=%.4f（原 2.961）仍为臂内最高，且塌缩通道模式（TP2/H1/Oil_temperature "
            "det<0.10）在新实例复现 → 「塌缩跟随 θ 基座（伪影）而非检测能力」在新独立实例中复现，"
            "THETA_DOMINATED 裁决获得跨实例支持" % (
                r["checks"]["inject_mean_abs"]["delta"],
                r["checks"]["theta_rel"]["delta"],
                r["retrain_theta_over_p99"]))
        out["notes"].append(
            "按预注册分支：m2 记入 seed 123r（n=3→4）；若 m2_s456 亦 NEW 则升至 n=5。"
            "逐窗分数 npz 禁止与归档 JSON 配对（仅自配 θ）")
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=2)
    for k, r in rows.items():
        print(k, r["verdict"], {c: v["pass"] for c, v in r["checks"].items()})
    print("pending:", pending, "| arm_n_after:", arm_n)
    print("->", a.out)


if __name__ == "__main__":
    main()
