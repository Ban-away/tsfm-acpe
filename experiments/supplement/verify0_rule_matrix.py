#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_rule_matrix: 规则族矩阵检验 —— "cond 放大 FiLM 贡献"是不是选点规则伪影。
做法：对 all_scores 里全部 24 条选点规则逐条计算 D-A 综合分差（global vs cond，
同 seed 交集），再看 cond_gap > global_gap 的规则占比。
零服务器算力，只读本地 JSON。
"""
import os
import json
import glob
import statistics as st

BASE = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\E3_工况处理四臂"
OUT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\verify0_rule_matrix.json"


def load():
    runs = {}
    for p in glob.glob(os.path.join(BASE, "e3_*.json")):
        fn = os.path.basename(p)[:-5]
        parts = fn.split("_")
        arm = parts[1]
        if arm not in ("A", "D"):
            continue
        try:
            seed = int([x for x in parts if x.startswith("seed")][0][4:])
        except IndexError:
            continue
        tag = "cond" if fn.endswith("_cond") else ("fixed99" if fn.endswith("_fixed99") else "global")
        d = json.load(open(p, encoding="utf-8"))
        runs[(arm, seed, tag)] = d
    return runs


def main():
    runs = load()
    seeds = {t: sorted({s for (a, s, tt) in runs if tt == t}) for t in ("global", "cond")}
    common = sorted(set(seeds["global"]) & set(seeds["cond"]))
    rules = sorted(runs[("A", common[0], "global")]["all_scores"].keys())

    matrix = {}
    for r in rules:
        row = {}
        for tag in ("global", "cond"):
            gaps, av, dv = [], [], []
            for s in common:
                a = runs.get(("A", s, tag))
                dd = runs.get(("D", s, tag))
                if not a or not dd:
                    continue
                ca = a["all_scores"].get(r, {}).get("composite_8")
                cd = dd["all_scores"].get(r, {}).get("composite_8")
                if ca is None or cd is None:
                    continue
                av.append(ca); dv.append(cd); gaps.append(cd - ca)
            if gaps:
                row[tag] = {
                    "A": round(st.mean(av), 4),
                    "D": round(st.mean(dv), 4),
                    "gap": round(st.mean(gaps), 4),
                    "n_pos": sum(1 for g in gaps if g > 0),
                    "n": len(gaps),
                }
        if "global" in row and "cond" in row:
            row["cond_minus_global"] = round(row["cond"]["gap"] - row["global"]["gap"], 4)
            row["ratio"] = round(row["cond"]["gap"] / row["global"]["gap"], 3) if row["global"]["gap"] else None
        matrix[r] = row

    pairs = [(k, v) for k, v in matrix.items() if "cond_minus_global" in v]
    n_more = sum(1 for k, v in pairs if v["cond_minus_global"] > 0)
    deltas = [v["cond_minus_global"] for k, v in pairs]
    ratios = [v["ratio"] for k, v in pairs if v["ratio"] is not None]

    # 规则族平均（不是某一条）
    rule_family = {}
    for tag in ("global", "cond"):
        gs = [v[tag]["gap"] for k, v in matrix.items() if tag in v]
        rule_family[tag] = {
            "mean_gap_over_rules": round(st.mean(gs), 4),
            "min": round(min(gs), 4), "max": round(max(gs), 4),
            "p25": round(sorted(gs)[len(gs) // 4], 4),
            "p75": round(sorted(gs)[3 * len(gs) // 4], 4),
            "n_rules": len(gs),
        }

    # 单 seed 明细：固定单条规则 max_P99 下 A/D 各自
    per_seed = {}
    for s in common:
        row = {}
        for tag in ("global", "cond"):
            a = runs.get(("A", s, tag)); dd = runs.get(("D", s, tag))
            if not a or not dd:
                continue
            row[tag] = {
                "A_maxP99": round(a["all_scores"]["max_P99"]["composite_8"], 4),
                "D_maxP99": round(dd["all_scores"]["max_P99"]["composite_8"], 4),
                "A_best": round(a["best_composite"], 4),
                "D_best": round(dd["best_composite"], 4),
                "A_best_rule": a["best_score"], "D_best_rule": dd["best_score"],
            }
        per_seed[s] = row

    res = {
        "common_seeds": common,
        "n_rules": len(rules),
        "rules": rules,
        "matrix": matrix,
        "rule_family": rule_family,
        "test": {
            "rules_where_cond_gap_larger": n_more,
            "of": len(pairs),
            "delta_median": round(st.median(deltas), 4),
            "delta_min": min(deltas), "delta_max": max(deltas),
            "ratio_median": round(st.median(ratios), 3),
        },
        "per_seed": per_seed,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("common seeds:", common, "| n_rules:", len(rules))
    print("\n规则族（24 条规则上的 gap 分布）：")
    for t, v in rule_family.items():
        print(f"  {t}: mean={v['mean_gap_over_rules']} [{v['min']}, {v['max']}] p25={v['p25']} p75={v['p75']}")
    print(f"\ncond_gap > global_gap 的规则数: {n_more}/{len(pairs)}")
    print(f"delta(cond-global) 中位={st.median(deltas)} 范围[{min(deltas)}, {max(deltas)}]")
    print(f"比值中位={st.median(ratios)}")
    print("\n逐规则 gap（global -> cond）：")
    for k in rules:
        v = matrix[k]
        if "global" in v and "cond" in v:
            print(f"  {k:14s} {v['global']['gap']:+.4f} -> {v['cond']['gap']:+.4f}  d={v['cond_minus_global']:+.4f}  (G:{v['global']['n_pos']}/{v['global']['n']} C:{v['cond']['n_pos']}/{v['cond']['n']})")


if __name__ == "__main__":
    main()
