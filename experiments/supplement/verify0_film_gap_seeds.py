# -*- coding: utf-8 -*-
"""verify0_film_gap_seeds.py — DS02 FiLM 相对贡献 (D-A 同 seed 配对差) 的多 seed 稳健性 (纯本地 CPU 只读)

背景
  上一轮 (a89841b) 在 s42 单点上发现: cond 格内归一化下 D(FiLM)-A(no-FiLM) 综合8 差
  从 +0.0314 扩大到 +0.1360 (约 4.3x)。单点无法排除 seed 噪声, 本轮用
  基线 5 seed (42/123/456/789/2024) 与 cond 3 seed (42/123/456) 做分布对照。

口径
  - 同 seed 配对消除 seed 效应; 跨协议种子数不同 (5 vs 3), 故不做配对 t 检验,
    只做区间分离判据 (cond gap 最小值 > base gap 最大值 => 分离)。
  - DS02 单数据集; 综合分与零能力下限 (1.5+prec)/5 同看; 不跨机组合并 AUC。

输出: verify0_film_gap_seeds.json
"""
import json
import os
import numpy as np

ROOT = r"D:/Personal/wxw/西北工业大学/学习/0-毕业论文/方案与实验/实验结果/F_混合工况专项"
SUB = os.path.join(ROOT, "E3_工况处理四臂")

BASE_SEEDS = (42, 123, 456, 789, 2024)
COND_SEEDS = (42, 123, 456)          # D 臂 3 seed 齐; A 臂 s456 仍在跑 -> 配对自动取交集


def find(name):
    for d in (ROOT, SUB):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(name)


def summ(tag):
    d = json.load(open(find(f"e3_{tag}.json"), encoding="utf-8"))
    bm = d["best_metrics"]
    return {
        "composite_8": float(d["best_composite"]),
        "composite_5": float(d.get("best_composite_5") or 0.0),
        "score_rule": d["best_score"],
        "auc_full": float(bm["auc_full"]),
        "auc_late": float(bm["auc_late"]),
        "f1": float(bm["f1"]),
        "prec": float(bm["prec"]),
        "rec": float(bm["rec"]),
        "floor_8": (1.5 + float(bm["prec"])) / 5.0,
    }


def stat(vals):
    v = np.asarray(vals, dtype=float)
    return {
        "mean": round(float(v.mean()), 4),
        "std": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4),
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "n": int(len(v)),
        "n_pos": int((v > 0).sum()),
        "vals": [round(x, 4) for x in v],
    }


out = {"meta": {
    "what": "DS02 FiLM 相对贡献 (同 seed D-A 配对差): 基线 5 seed vs cond 3 seed",
    "dataset": "N-CMAPSS DS02-006, units 11/14/15/20",
    "date": "2026-11-12",
    "arms": {"D": "FiLM conditioned", "A": "no FiLM (none)"},
    "caveat": ("DS02 only; per-unit protocol; no cross-unit merged AUC; composite compared with "
               "zero-ability floor (1.5+prec)/5; 5 vs 3 seeds -> no paired test, interval separation only"),
    "why": "test whether the single-seed 4.3x gap amplification (a89841b) is seed noise or systematic",
}, "per_seed": {}, "gap": {}, "verdict": {}}

# ---------------------------------------------------------------- per-seed arms
# 只对两臂文件都存在的 seed 做配对 (A s456 cond 尚未落地 -> cond 配对 n=2, 已在 meta 标注)
def _have(tag):
    try:
        find(f"e3_{tag}.json")
        return True
    except FileNotFoundError:
        return False


for s in BASE_SEEDS:
    out["per_seed"][f"s{s}_base"] = {"A": summ(f"A_none_seed{s}"), "D": summ(f"D_film_seed{s}")}
missing = []
for s in COND_SEEDS:
    ok = _have(f"A_none_seed{s}_cond") and _have(f"D_film_seed{s}_cond")
    if ok:
        out["per_seed"][f"s{s}_cond"] = {"A": summ(f"A_none_seed{s}_cond"),
                                         "D": summ(f"D_film_seed{s}_cond")}
    else:
        missing.append(s)
        out["per_seed"][f"s{s}_cond"] = {"A": None if not _have(f"A_none_seed{s}_cond") else summ(f"A_none_seed{s}_cond"),
                                         "D": None if not _have(f"D_film_seed{s}_cond") else summ(f"D_film_seed{s}_cond"),
                                         "note": "arm missing -> excluded from gap"}
out["meta"]["cond_paired_seeds"] = [s for s in COND_SEEDS if s not in missing]
out["meta"]["cond_unpaired_seeds"] = missing
COND_PAIRED = tuple(s for s in COND_SEEDS if s not in missing)

for proto, seeds in (("base", BASE_SEEDS), ("cond", COND_PAIRED)):
    rows = {}
    for s in seeds:
        A = summ(f"A_none_seed{s}" + ("" if proto == "base" else "_cond"))
        D = summ(f"D_film_seed{s}" + ("" if proto == "base" else "_cond"))
        rows[f"s{s}"] = {
            "d_composite_8": round(D["composite_8"] - A["composite_8"], 4),
            "d_composite_5": round(D["composite_5"] - A["composite_5"], 4),
            "d_auc_full": round(D["auc_full"] - A["auc_full"], 4),
            "d_auc_late": round(D["auc_late"] - A["auc_late"], 4),
            "A_above_floor_8": round(A["composite_8"] - A["floor_8"], 4),
            "D_above_floor_8": round(D["composite_8"] - D["floor_8"], 4),
            "A_composite_8": round(A["composite_8"], 4),
            "D_composite_8": round(D["composite_8"], 4),
            "A_rule": A["score_rule"], "D_rule": D["score_rule"],
        }
    out["gap"][proto] = {
        "per_seed": rows,
        "d_composite_8": stat([rows[k]["d_composite_8"] for k in rows]),
        "d_composite_5": stat([rows[k]["d_composite_5"] for k in rows]),
        "d_auc_full": stat([rows[k]["d_auc_full"] for k in rows]),
        "d_auc_late": stat([rows[k]["d_auc_late"] for k in rows]),
    }

# ---------------------------------------------------------------- 分离判据
b8 = out["gap"]["base"]["d_composite_8"]
c8 = out["gap"]["cond"]["d_composite_8"]
bA = out["gap"]["base"]["d_auc_full"]
cA = out["gap"]["cond"]["d_auc_full"]
sep8 = c8["min"] > b8["max"]
sepA = cA["min"] > bA["max"]
ratio8 = c8["mean"] / b8["mean"] if b8["mean"] else None
ratioA = cA["mean"] / bA["mean"] if bA["mean"] else None

# 绝对水平: cond 下 A 臂是否已贴地 (相对零能力下限)
a_above = [out["gap"]["cond"]["per_seed"][k]["A_above_floor_8"] for k in out["gap"]["cond"]["per_seed"]]
d_above = [out["gap"]["cond"]["per_seed"][k]["D_above_floor_8"] for k in out["gap"]["cond"]["per_seed"]]

# ---------------------------------------------------------------- 选点规则混杂检查
# 每个 run 的 best_composite 都是在若干候选阈值规则里挑最优 -> 规则本身是随机变量。
# 若基线各 seed 选了不同规则而 cond 各 seed 选了同一规则, 则 gap 的区间宽度差异
# 部分来自"选点方差", 不是纯 FiLM 效应 -> 3.5x 只能当上限, 需固定规则重算。
rules_base = {k: (v["A_rule"], v["D_rule"]) for k, v in out["gap"]["base"]["per_seed"].items()}
rules_cond = {k: (v["A_rule"], v["D_rule"]) for k, v in out["gap"]["cond"]["per_seed"].items()}
distinct_base = max(len({p[0] for p in rules_base.values()}), len({p[1] for p in rules_base.values()}))
distinct_cond = max(len({p[0] for p in rules_cond.values()}), len({p[1] for p in rules_cond.values()}))
confound = distinct_base >= 4 and distinct_cond <= 2

out["rule_selection"] = {
    "base_per_seed": {k: list(v) for k, v in rules_base.items()},
    "cond_per_seed": {k: list(v) for k, v in rules_cond.items()},
    "n_distinct_rules_base_per_arm": distinct_base,
    "n_distinct_rules_cond_per_arm": distinct_cond,
    "confound_present": bool(confound),
    "note": ("baseline seeds each pick a different (A,D) rule pair, cond seeds collapse to a single "
             "rule -> part of the interval-width difference is rule-selection variance, not FiLM"
             if confound else "rule selection is stable across seeds"),
}

out["verdict"] = {
    "base_gap_8": b8, "cond_gap_8": c8,
    "base_gap_auc_full": bA, "cond_gap_auc_full": cA,
    "ratio_composite8": round(ratio8, 2) if ratio8 else None,
    "ratio_auc_full": round(ratioA, 2) if ratioA else None,
    "interval_separated_8": bool(sep8),
    "interval_separated_auc_full": bool(sepA),
    "cond_A_above_floor_8": a_above,
    "cond_D_above_floor_8": d_above,
    "rule_confound": bool(confound),
    "statement": None,
}

_head = ("SEED-ROBUST (受选点规则混杂限制)" if confound else "SEED-ROBUST") if (sep8 or sepA) else None

if sep8 or sepA:
    out["verdict"]["statement"] = (
        f"{_head}: 基线 5 seed 上 D-A 综合8 差 {b8['mean']:+.4f} (std {b8['std']:.4f}, "
        f"{b8['n_pos']}/{b8['n']} 正), cond {c8['n']} 配对 seed 上 {c8['mean']:+.4f} (std {c8['std']:.4f}, "
        f"{c8['n_pos']}/{c8['n']} 正), 比值 {ratio8:.1f}x"
        + ("; 两协议区间不重叠" if sep8 else "")
        + f"。auc_full 差 {bA['mean']:+.4f} -> {cA['mean']:+.4f} (比值 {ratioA:.1f}x"
        + (", 区间不重叠)" if sepA else ", 区间重叠)") +
        (f"。但基线 {len(rules_base)} 个基线 seed 中单臂最多出现 {distinct_base} 种不同选点规则而 cond 全部收敛到同一规则, "
         "故区间窄化含选点方差坍缩的成分 -> 3.5x 只能作为上限表述, 严格对照须固定规则 (latehalf_P85) 重算基线。"
         if confound else "")
    )
elif c8["mean"] > b8["mean"] and c8["n_pos"] == c8["n"] and b8["n_pos"] >= b8["n"] - 1:
    out["verdict"]["statement"] = (
        f"DIRECTIONAL BUT OVERLAPPING: 均值方向一致 (基线 {b8['mean']:+.4f} -> cond {c8['mean']:+.4f}, "
        f"{ratio8:.1f}x), 但 5 vs 3 seed 区间重叠, 不能称 seed 稳健。原 4.3x 表述应降级为"
        "'单 seed 观察 + 均值方向一致', 正文需给区间。"
    )
else:
    out["verdict"]["statement"] = (
        f"NOT ROBUST: 基线 {b8['mean']:+.4f} vs cond {c8['mean']:+.4f}, 方向/幅度不稳定 -> "
        "上轮 4.3x 放大结论需撤回或限定为单 seed 现象, 不得写入正文。"
    )

with open(os.path.join(ROOT, "verify0_film_gap_seeds.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print(json.dumps({
    "verdict": out["verdict"]["statement"],
    "base_8": b8, "cond_8": c8,
    "base_auc": bA, "cond_auc": cA,
    "cond_A_above_floor": a_above, "cond_D_above_floor": d_above,
    "base_rules": {k: out["gap"]["base"]["per_seed"][k]["A_rule"] + "|" + out["gap"]["base"]["per_seed"][k]["D_rule"] for k in out["gap"]["base"]["per_seed"]},
    "cond_rules": {k: out["gap"]["cond"]["per_seed"][k]["A_rule"] + "|" + out["gap"]["cond"]["per_seed"][k]["D_rule"] for k in out["gap"]["cond"]["per_seed"]},
}, ensure_ascii=False, indent=1))
