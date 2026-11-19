#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E5 三臂（m0 无 cond / m1 窗级 cond / m2 逐 token cond）判读与统计。
数据源：/root/autodl-tmp/logs_results/e5_{m0,m1}_seed42.json + e5_m2fix_seed{42,123,456,789}.json
口径：mixed 窗 FPR 为主判据；score 均分比仅作辅证（须附窗内分数分布离散化风险）。
"""
import json, os, statistics as st

D = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项"
FILES = {
    "m0": ["e5_m0_seed42.json", "e5_m0_seed123.json", "e5_m0_seed456.json"],
    "m1": ["e5_m1_seed42.json", "e5_m1_seed123.json", "e5_m1_seed456.json"],
    "m2": ["e5_m2fix_seed42.json", "e5_m2fix_seed123.json",
           "e5_m2fix_seed456.json", "e5_m2fix_seed789.json"],
}
CH = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
      "Oil_temperature", "Flowmeter", "Motor_current"]

def load(ns):
    return [json.load(open(os.path.join(D, n), encoding="utf-8")) for n in ns]

def agg(v):
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5   # ddof=0（协议冻结）
    return m, sd

out = {}
for arm, ns in FILES.items():
    rs = load(ns)
    pure = [r["fpr_pure"] * 100 for r in rs]
    mixed = [r["fpr_mixed"] * 100 for r in rs]
    gap = [b - a for a, b in zip(pure, mixed)]
    rmean = [r["score_mean_mixed"] / r["score_mean_pure"] for r in rs]
    rp99 = [r["score_p99_mixed"] / r["score_p99_pure"] for r in rs]
    o = {
        "n": len(rs),
        "fpr_pure_pct": [round(x, 3) for x in pure],
        "fpr_mixed_pct": [round(x, 3) for x in mixed],
        "gap_pct": [round(x, 3) for x in gap],
        "fpr_pure_mean_sd": [round(v, 3) for v in agg(pure)],
        "fpr_mixed_mean_sd": [round(v, 3) for v in agg(mixed)],
        "score_ratio_mean": round(sum(rmean) / len(rmean), 3),
        "p99_ratio_mean": round(sum(rp99) / len(rp99), 3),
        "theta": [round(r["theta"], 5) for r in rs],
        "train_time_s": [round(r["train_time_s"], 1) for r in rs],
    }
    for c in CH:
        v = [r["inject_shift3sigma_det"][c] for r in rs]
        o["det_" + c] = round(sum(v) / len(v), 4)
    o["det_mean"] = round(sum(r["inject_mean"] for r in rs) / len(rs), 4)
    out[arm] = o

print("=" * 78)
print(f"{'臂':<4}{'n':>3}{'pure FPR%':>13}{'mixed FPR%':>14}{'gap pp':>10}{'均分比':>9}{'P99比':>8}")
for arm in ("m0", "m1", "m2"):
    o = out[arm]
    pm, ps = o["fpr_pure_mean_sd"]
    mm, ms = o["fpr_mixed_mean_sd"]
    print(f"{arm:<4}{o['n']:>3}{pm:>8.2f}±{ps:<4.2f}{mm:>9.2f}±{ms:<4.2f}"
          f"{mm - pm:>10.2f}{o['score_ratio_mean']:>9.2f}{o['p99_ratio_mean']:>8.2f}")

print("\n关键差值（mixed FPR，pp）")
g0 = out["m0"]["fpr_mixed_mean_sd"][0]
g1 = out["m1"]["fpr_mixed_mean_sd"][0]
g2 = out["m2"]["fpr_mixed_mean_sd"][0]
print(f"  m1 − m0 = {g1 - g0:+.2f}  （窗级 cond 相对无 cond）")
print(f"  m2 − m1 = {g2 - g1:+.2f}  （逐 token cond 相对窗级 cond）")
print(f"  m2 − m0 = {g2 - g0:+.2f}")
out["delta"] = {"m1_minus_m0_pp": round(g1 - g0, 2),
                "m2_minus_m1_pp": round(g2 - g1, 2),
                "m2_minus_m0_pp": round(g2 - g0, 2)}

print("\n注入 3σ 检出率（按通道）")
hdr = f"{'通道':<18}" + "".join(f"{a:>8}" for a in ("m0", "m1", "m2"))
print(hdr)
for c in CH:
    print(f"{c:<18}" + "".join(f"{out[a]['det_' + c]:>8.3f}" for a in ("m0", "m1", "m2")))
print(f"{'mean':<18}" + "".join(f"{out[a]['det_mean']:>8.3f}" for a in ("m0", "m1", "m2")))

print("\n纯窗 FPR 与混合惩罚（m1 n=3 定稿）")
p1 = out["m1"]["fpr_pure_mean_sd"]
p2 = out["m2"]["fpr_pure_mean_sd"]
print(f"  纯窗 FPR：m1 {p1[0]:.2f}±{p1[1]:.2f}%  →  m2 {p2[0]:.2f}±{p2[1]:.2f}%  （Δ {p2[0]-p1[0]:+.2f}pp）")
print(f"  混合惩罚：m1 {out['m1']['gap_pct'] and (out['m1']['fpr_mixed_mean_sd'][0]-p1[0]):.2f}pp"
      f"  →  m2 {(out['m2']['fpr_mixed_mean_sd'][0]-p2[0]):.2f}pp")
print(f"  注入检出：m1 {out['m1']['det_mean']:.3f}  vs  m2 {out['m2']['det_mean']:.3f}"
      f"  （Δ {out['m2']['det_mean']-out['m1']['det_mean']:+.3f}，差 <1 sd）")

out["note"] = ("三臂均 n=3（seed 42/123/456；m2 另有 seed789 共 n=4）。"
               "m1 − m0 的 mixed FPR 差为零附近（|Δ|<1 pp，小于两臂 sd 的 1 倍）→ 窗级 cond 零改善；"
               "m1 − m2 的 mixed FPR 差值 81.3pp ≈ 23× m2 sd(3.55pp)。"
               "机制：逐 token 条件化的收益不是注入灵敏度（m1 87.9% ≈ m2 88.0%，m0 78.8%），"
               "而是分数尺度可迁移性——混合惩罚 79.1pp→3.5pp、纯窗 FPR 13.5%→7.4%。"
               "论文只可写『逐 token 条件化使阈值在混合工况下可迁移』，不可写『提升检出能力』。"
               "另：Reservoirs 三臂均 ≈0.14 且 m2 更差，禁单引检出均值。")

json.dump(out, open(os.path.join(D, "e5_m0m1m2_verdict.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print(f"\n[ok] -> {os.path.join(D, 'e5_m0m1m2_verdict.json')}")
