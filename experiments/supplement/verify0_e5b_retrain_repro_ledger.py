#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify0_e5b_retrain_repro_ledger.py  (zero-GPU)

目的
----
2026-11-18 14:35 logs_results 被清空，E5b(MetroPT-3) 的 4 个检查点
(m1/m2 x seed123/456) 随之丢失，服务器侧 q41 队列以同 seed 重训恢复。
但**指标 JSON 与本地归档均已存在**，因此重训产物的身份必须先裁决：

  A) 同实例(SAME_INSTANCE)：重训 ck 与归档 JSON 是同一模型 -> 逐窗分数 npz
     可与归档 JSON 配对使用；
  B) 新实例(NEW_INSTANCE)：权重漂移 -> 逐窗分数只能作为**新的独立重复**，
     禁止与归档 JSON 的 theta / inject_mean 配对（同 A 臂 bs32/acc2 之坑）。

本脚本只做三件事（全部读本地 JSON，零算力）：
  1. 固化 4 个待重训 run 的期望值（theta / p99_pure / inject_mean / FPR）；
  2. 预注册容差与判定分支（在任何新数字落盘之前写死，防事后拟合）；
  3. 复算 E5b theta 基座离散度，核对 8.94x 与臂内 3.38x 两个已引数字；
     并给出 n=3 -> n=5 时注入列均值/标准误的变化预期。
"""
import argparse
import json
import os
import statistics as st

ARMS = ["m0", "m1", "m2"]
SEEDS = [42, 123, 456]

# ---- 预注册容差（写死，禁止在看到重训结果后调整）----
TOL = {
    "theta_rel": 0.10,        # |d theta| / theta
    "p99_pure_rel": 0.10,     # |d p99_pure| / p99_pure
    "inject_mean_abs": 0.05,  # |d inject_mean|
}
DECISION = {
    "SAME_INSTANCE": "三项全部落在容差内 -> 重训 ck 可继承归档 JSON 的 theta 基座，"
                     "逐窗分数 npz 允许与归档 JSON 配对",
    "NEW_INSTANCE": "任一项超容差 -> 重训 ck 视为新独立重复(seed 记 123r/456r)，"
                    "theta 必须由新 ck 自身 val 纯窗重算，逐窗分数禁止与归档 JSON 配对",
}


def load_rows(d):
    rows = {}
    for arm in ARMS:
        for seed in SEEDS:
            p = os.path.join(d, "e5_m3_%s_seed%d.json" % (arm, seed))
            if not os.path.exists(p):
                continue
            j = json.load(open(p))
            rows[(arm, seed)] = {
                "theta": j["theta"],
                "p99_pure": j["score_p99_pure"],
                "theta_over_p99": j["theta"] / j["score_p99_pure"],
                "mean_pure": j["score_mean_pure"],
                "inject_mean": j["inject_mean"],
                "fpr_pure_pct": 100.0 * j["fpr_pure"],
                "fpr_mixed_pct": 100.0 * j["fpr_mixed"],
            }
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".",
                    help="归档 e5_m3_*.json 所在目录")
    ap.add_argument("--out", default="verify0_e5b_retrain_repro_ledger.json")
    a = ap.parse_args()

    rows = load_rows(a.dir)

    # 1) q41 待重训的 4 个 run（archived = 期望值）
    target = [("m1", 123), ("m1", 456), ("m2", 123), ("m2", 456)]
    expected = {}
    for k in target:
        if k in rows:
            r = rows[k]
            expected["%s_s%d" % k] = {
                "theta": round(r["theta"], 4),
                "p99_pure": round(r["p99_pure"], 4),
                "theta_over_p99": round(r["theta_over_p99"], 4),
                "inject_mean": round(r["inject_mean"], 4),
                "tolerance_abs": {
                    "theta": round(TOL["theta_rel"] * r["theta"], 4),
                    "p99_pure": round(TOL["p99_pure_rel"] * r["p99_pure"], 4),
                    "inject_mean": TOL["inject_mean_abs"],
                },
            }

    # 2) theta 基座离散度复算（仅用已有行，排除待重训 4 行同样读数重复计入）
    ratios = {k: v["theta_over_p99"] for k, v in rows.items()}
    all_ratio = sorted(ratios.values())
    disp_all = all_ratio[-1] / all_ratio[0] if all_ratio else None
    m2_ratio = sorted(v["theta_over_p99"] for k, v in rows.items() if k[0] == "m2")
    disp_m2 = m2_ratio[-1] / m2_ratio[0] if len(m2_ratio) > 1 else None

    # 3) n 变化对注入列均值的预期（不影响已定的 THETA_DOMINATED 裁决）
    inj = {}
    for arm in ARMS:
        vals = [v["inject_mean"] for k, v in rows.items() if k[0] == arm]
        if len(vals) >= 2:
            inj[arm] = {
                "n": len(vals),
                "mean": round(st.mean(vals), 4),
                "sd_ddof0": round(st.pstdev(vals), 4),
                "se": round(st.pstdev(vals) / len(vals) ** 0.5, 4),
                "n5_expected_se_if_same_sd": round(st.pstdev(vals) / 5 ** 0.5, 4),
            }

    out = {
        "purpose": "E5b(MetroPT-3) ck 重训产物身份预注册：同实例 or 新独立重复",
        "generated_by": "verify0_e5b_retrain_repro_ledger.py (zero-GPU)",
        "trigger": "2026-11-18 14:35 logs_results 清空致 m1/m2 x seed123/456 四个 ck 丢失，q41 同 seed 重训",
        "tolerances": TOL,
        "decision_rules": DECISION,
        "expected_from_archive": expected,
        "theta_basis": {
            "n_runs": len(rows),
            "ratios": {("%s_s%d" % k): round(v, 4) for k, v in ratios.items()},
            "dispersion_max_over_min": round(disp_all, 3) if disp_all else None,
            "m2_within_arm_dispersion": round(disp_m2, 3) if disp_m2 else None,
            "note": "离散度 = theta/p99_pure 的最大最小比；>3x 判 theta 基座不可比，"
                    "是该数据集不得跨臂比较的判据（E5b 已判 THETA_DOMINATED）",
        },
        "inject_column": inj,
        "post_retrain_actions": [
            "对 4 个重训 ck 各跑一次纯前向取逐窗分数（约 300 s/臂，需 GPU）",
            "先只比对 theta / p99_pure / inject_mean 三项 -> 判 SAME_INSTANCE 或 NEW_INSTANCE",
            "判 NEW_INSTANCE 时：新 ck 自行重算 theta，作为 seed 123r/456r 追加，m1/m2 由 n=3 升 n=5",
            "无论何分支：禁止把新 npz 的逐窗分数与归档 JSON 的 theta 拼在同一次裁决里",
        ],
    }
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out["theta_basis"], ensure_ascii=False, indent=2))
    print("expected:", json.dumps(expected, ensure_ascii=False)[:600])
    print("->", a.out)


if __name__ == "__main__":
    main()
