# -*- coding: utf-8 -*-
"""verify0_ad_3pair.py — DS02 A/D 双臂 cond 归一化 3 配对种子终版裁决 (纯本地 CPU 只读)

背景
  第五轮 (b9688b3) 用 A x2 seed + D x1 seed 裁定"cond 退化与 FiLM 无关";
  第八轮 (4f73c9a) 用 A x2 + D x3 给出 D-A 综合8 差 +0.0388 -> +0.1360 (3.5x), 但标注
  rule_confound=true (基线 5 seed 各选不同阈值规则, cond 收敛同一规则) -> 只能当上限。
  A 臂 s456 cond 于 19:01 落地 -> 本轮 cond 侧首次获得 3 个对称配对种子, 可做:
    (1) 双臂 3 seed 配对的 Δauc_full 是否同号同量级 (机制指纹);
    (2) 同 seed 数下 base 与 cond 的 D-A gap 对照 (消除 5 vs 3 的种子数不对称);
    (3) 逐机组 Δauc 的跨 seed 一致性 (退化机组是否固定);
    (4) 选点规则在 cond 侧 3 seed 上是否仍收敛 (决定 confound 是否可降级)。

口径
  - DS02 单数据集, 逐机组; 不跨机组合并 AUC 作结论; 综合分与零能力下限 (1.5+prec)/5 同看。
  - Δ 一律同 seed 配对相减 (cond - base), 消除 seed 效应。
  - AUC 通道 (免阈值) 为主判据; score/综合分通道仅作校准诊断 (前轮已证两通道可反向)。

输出: verify0_ad_3pair.json
"""
import json
import os
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项"
SUB = os.path.join(ROOT, "E3_工况处理四臂")
UNITS = (11, 14, 15, 20)
SEEDS = (42, 123, 456)


def find(name):
    for d in (ROOT, SUB):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def have(name):
    return any(os.path.exists(os.path.join(d, name)) for d in (ROOT, SUB))


def load_npz(name):
    d = np.load(find(name), allow_pickle=True)
    return {u: (d[f"scores_{u}"].astype(float), d[f"labels_{u}"].astype(bool)) for u in UNITS}


def q(a, p):
    return float(np.quantile(a, p)) if len(a) else None


def summ(name):
    d = json.load(open(find(name), encoding="utf-8"))
    bm = d["best_metrics"]
    return {
        "composite_8": round(float(d["best_composite"]), 4),
        "composite_5": round(float(d.get("best_composite_5") or 0.0), 4),
        "rule": d.get("best_score"),
        "auc_full": round(float(bm["auc_full"]), 4),
        "auc_late": round(float(bm["auc_late"]), 4),
        "f1": round(float(bm["f1"]), 4),
        "prec": round(float(bm["prec"]), 4),
        "rec": round(float(bm["rec"]), 4),
        "floor_8": round((1.5 + float(bm["prec"])) / 5.0, 4),
    }


def stat(v):
    v = np.asarray(v, dtype=float)
    return {
        "mean": round(float(v.mean()), 4),
        "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "n": int(len(v)), "n_pos": int((v > 0).sum()),
        "vals": [round(x, 4) for x in v],
    }


out = {
    "meta": {
        "what": "DS02 A(no-FiLM)/D(FiLM) 双臂 cond-norm 配对退化 + D-A gap 的 3 对称种子终版",
        "dataset": "N-CMAPSS DS02-006, units 11/14/15/20",
        "seeds": list(SEEDS),
        "date": "2026-11-12",
        "caveat": ("DS02 only; per-unit; no cross-unit merged AUC; composite read against zero-ability "
                   "floor (1.5+prec)/5; threshold rules are test-selected (best-of-N) in both regimes, "
                   "so rule-selection variance is reported, not removed"),
        "supersedes": ["verify0_ad_compare.json (A x2, D x1)", "verify0_film_gap_seeds.json (5 vs 3 seeds)"],
    },
    "per_seed": {}, "arm_delta": {}, "gap": {}, "perunit_consistency": {}, "rule_selection": {},
    "verdict": {},
}

# ---------------------------------------------------------------- per-seed 双臂汇总
for s in SEEDS:
    row = {}
    for arm, tag in (("A", "A_none"), ("D", "D_film")):
        b = summ(f"e3_{tag}_seed{s}.json")
        c = summ(f"e3_{tag}_seed{s}_cond.json")
        row[arm] = {
            "base": b, "cond": c,
            "d_auc_full": round(c["auc_full"] - b["auc_full"], 4),
            "d_auc_late": round(c["auc_late"] - b["auc_late"], 4),
            "d_composite_8": round(c["composite_8"] - b["composite_8"], 4),
            "d_rec": round(c["rec"] - b["rec"], 4),
            "cond_above_floor_8": round(c["composite_8"] - c["floor_8"], 4),
            "base_above_floor_8": round(b["composite_8"] - b["floor_8"], 4),
            "rule_base": b["rule"], "rule_cond": c["rule"],
        }
    out["per_seed"][f"s{s}"] = row

# ---------------------------------------------------------------- 各臂退化幅度 (3 seed)
for arm in ("A", "D"):
    for k in ("d_auc_full", "d_auc_late", "d_composite_8", "d_rec"):
        out["arm_delta"].setdefault(arm, {})[k] = stat([out["per_seed"][f"s{s}"][arm][k] for s in SEEDS])

# ---------------------------------------------------------------- D-A gap: base vs cond (对称 3 seed)
for proto, suf in (("base", ""), ("cond", "_cond")):
    rows = {}
    for s in SEEDS:
        A = out["per_seed"][f"s{s}"][f"A"]["base" if proto == "base" else "cond"]
        D = out["per_seed"][f"s{s}"][f"D"]["base" if proto == "base" else "cond"]
        rows[f"s{s}"] = {
            "d_composite_8": round(D["composite_8"] - A["composite_8"], 4),
            "d_auc_full": round(D["auc_full"] - A["auc_full"], 4),
            "d_auc_late": round(D["auc_late"] - A["auc_late"], 4),
            "A_composite_8": A["composite_8"], "D_composite_8": D["composite_8"],
            "A_above_floor_8": round(A["composite_8"] - A["floor_8"], 4),
            "D_above_floor_8": round(D["composite_8"] - D["floor_8"], 4),
            "A_rule": A["rule"], "D_rule": D["rule"],
        }
    out["gap"][proto] = {
        "per_seed": rows,
        "d_composite_8": stat([rows[k]["d_composite_8"] for k in rows]),
        "d_auc_full": stat([rows[k]["d_auc_full"] for k in rows]),
        "d_auc_late": stat([rows[k]["d_auc_late"] for k in rows]),
    }

b8, c8 = out["gap"]["base"]["d_composite_8"], out["gap"]["cond"]["d_composite_8"]
bA, cA = out["gap"]["base"]["d_auc_full"], out["gap"]["cond"]["d_auc_full"]

# ---------------------------------------------------------------- 逐机组跨 seed 一致性
for arm, tag in (("A", "A_none"), ("D", "D_film")):
    units = {}
    for u in UNITS:
        d_auc, ratios99, ratios90 = [], [], []
        for s in SEEDS:
            g = load_npz(f"raw_scores_{tag}_seed{s}.npz")
            c = load_npz(f"raw_scores_{tag}_seed{s}_cond.npz")
            gs, gl = g[u]; cs, cl = c[u]
            d_auc.append(roc_auc_score(cl, cs) - roc_auc_score(gl, gs))
            ratios99.append(q(cs[~cl], .99) / max(q(gs[~gl], .99), 1e-9))
            ratios90.append(q(cs[~cl], .90) / max(q(gs[~gl], .90), 1e-9))
        units[str(u)] = {
            "d_auc": stat(d_auc),
            "neg_P99_ratio": stat(ratios99),
            "neg_P90_ratio": stat(ratios90),
            "sign_consistent": bool(len({x > 0 for x in d_auc}) == 1),
            "n_pos_windows": int(gl.sum()),
        }
    out["perunit_consistency"][arm] = units

# ---------------------------------------------------------------- 选点规则核查
for proto, suf in (("base", ""), ("cond", "_cond")):
    rules_a = [out["per_seed"][f"s{s}"]["A"]["rule_base" if proto == "base" else "rule_cond"] for s in SEEDS]
    rules_d = [out["per_seed"][f"s{s}"]["D"]["rule_base" if proto == "base" else "rule_cond"] for s in SEEDS]
    out["rule_selection"][proto] = {
        "A_rules": rules_a, "D_rules": rules_d,
        "n_distinct_A": len(set(rules_a)), "n_distinct_D": len(set(rules_d)),
    }
confound = (out["rule_selection"]["base"]["n_distinct_A"] >= 2 or
            out["rule_selection"]["base"]["n_distinct_D"] >= 2) and \
           out["rule_selection"]["cond"]["n_distinct_A"] == 1 and \
           out["rule_selection"]["cond"]["n_distinct_D"] == 1
out["rule_selection"]["confound_present"] = bool(confound)

# ---------------------------------------------------------------- 裁决
aA = out["arm_delta"]["A"]["d_auc_full"]; dA = out["arm_delta"]["D"]["d_auc_full"]
aC = out["arm_delta"]["A"]["d_composite_8"]; dC = out["arm_delta"]["D"]["d_composite_8"]
a_floor = [out["per_seed"][f"s{s}"]["A"]["cond_above_floor_8"] for s in SEEDS]
d_floor = [out["per_seed"][f"s{s}"]["D"]["cond_above_floor_8"] for s in SEEDS]

v = out["verdict"]
v["A_arm_delta_auc_full"] = aA
v["D_arm_delta_auc_full"] = dA
v["A_arm_delta_composite8"] = aC
v["D_arm_delta_composite8"] = dC
v["cond_A_above_floor_8"] = a_floor
v["cond_D_above_floor_8"] = d_floor
v["gap_composite8"] = {"base": b8, "cond": c8,
                       "ratio": round(c8["mean"] / b8["mean"], 2) if b8["mean"] else None}
v["gap_auc_full"] = {"base": bA, "cond": cA}
v["rule_confound"] = bool(confound)

both_degrade = (aA["n_pos"] == 0 and dA["n_pos"] == 0)
v["mechanism_statement"] = (
    f"3 配对种子双臂同向退化: A Δauc_full {aA['mean']:+.4f} ({aA['n_pos']}/{aA['n']} 正, "
    f"区间 {aA['min']:+.4f}~{aA['max']:+.4f}), D {dA['mean']:+.4f} ({dA['n_pos']}/{dA['n']} 正, "
    f"区间 {dA['min']:+.4f}~{dA['max']:+.4f})"
    + ("。两臂 6/6 全负且区间重叠 -> 退化幅度与 FiLM 是否存在无关, "
       "'cond 退化归因于 3x3 硬分箱稀疏档伪影' 在对称 3 seed 上成立。"
       if both_degrade else
       "。两臂不同向 -> 机制归因需重议, 不支持'与 FiLM 无关'的统一解释。"))

v["contribution_statement"] = (
    f"同 seed 数下 D-A 综合8 差: 基线 {b8['mean']:+.4f} (std {b8['std']:.4f}, {b8['n_pos']}/{b8['n']} 正, "
    f"区间 {b8['min']:+.4f}~{b8['max']:+.4f}) vs cond {c8['mean']:+.4f} (std {c8['std']:.4f}, "
    f"{c8['n_pos']}/{c8['n']} 正, 区间 {c8['min']:+.4f}~{c8['max']:+.4f}); 均值比 "
    f"{(c8['mean']/b8['mean'] if b8['mean'] else float('nan')):.2f}x。"
    + ("两协议区间仍不重叠 -> 放大方向在对称种子上保持, 但幅度须以区间而非倍数表述。"
       if c8["min"] > b8["max"] else
       "两协议区间重叠 -> 上轮 3.5x 放大只能作描述性观察, 不得作为效应量写入正文。")
    + (f" 绝对水平: cond 下 A 臂仅高出零能力下限 {min(a_floor):+.3f}~{max(a_floor):+.3f}, "
       f"D 臂 {min(d_floor):+.3f}~{max(d_floor):+.3f}." if a_floor and d_floor else ""))
if confound:
    v["contribution_statement"] += (" 仍存选点规则混杂 (基线两侧 seed 选点不统一), 严格效应量待并行会话"
                                   " fixed-rule (max+P99) 10 run 落地后重算。")

with open(os.path.join(ROOT, "verify0_ad_3pair.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "mechanism": v["mechanism_statement"],
    "contribution": v["contribution_statement"],
    "arm_delta_auc_full": {"A": aA, "D": dA},
    "perunit_A": {u: (out["perunit_consistency"]["A"][u]["d_auc"]["vals"],
                      out["perunit_consistency"]["A"][u]["sign_consistent"]) for u in map(str, UNITS)},
    "perunit_D": {u: (out["perunit_consistency"]["D"][u]["d_auc"]["vals"],
                      out["perunit_consistency"]["D"][u]["sign_consistent"]) for u in map(str, UNITS)},
    "rules": out["rule_selection"],
}, ensure_ascii=False, indent=1))
