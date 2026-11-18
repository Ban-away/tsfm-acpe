#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verify0_fixrule_gap: 固定选点规则下的 D-A 综合分差，三口径对齐。
动机：cond 侧自然选点 6/6 落在 latehalf_P85，基线侧自然选点分散 → 基线 vs cond 的
D-A 综合分差不可直接比。本脚本用同一条固定规则（max_P99）重算两侧、同时保留自然
选点口径作对照，量化"规则不一致"对 3.5~4.3x 放大结论的贡献。
只读本地 JSON，零服务器算力。
"""
import os
import json
import glob
import statistics as st

BASE = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\E3_工况处理四臂"
OUT = r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\实验结果\F_混合工况专项\verify0_fixrule_gap.json"
FIXED = "max_P99"
SEEDS = [42, 123, 456, 789, 2024]


def load_runs():
    runs = {}
    for p in glob.glob(os.path.join(BASE, "e3_*.json")):
        fn = os.path.basename(p)[:-5]
        parts = fn.split("_")
        arm = parts[1]                       # A / B / C / D
        if arm not in ("A", "D"):
            continue
        try:
            seed = int([x for x in parts if x.startswith("seed")][0][4:])
        except IndexError:
            continue
        tag = "global"
        if fn.endswith("_cond"):
            tag = "cond"
        elif fn.endswith("_fixed99"):
            tag = "fixed99"
        d = json.load(open(p, encoding="utf-8"))
        full = d.get("primary_fixed") or d.get("best_metrics") or {}
        runs[(arm, seed, tag)] = {
            "path": fn,
            "cfg_norm": d.get("config", {}).get("norm"),
            "best_rule": d.get("best_score"),
            "best_c8": d.get("best_composite"),
            "best_c5": d.get("best_composite_5"),
            "auc_full": full.get("auc_full"),
            "auc_late": full.get("auc_late"),
            "fixed_c8": d.get("all_scores", {}).get(FIXED, {}).get("composite_8"),
            "fixed_c5": d.get("all_scores", {}).get(FIXED, {}).get("composite_5"),
            "fixed_f1": d.get("all_scores", {}).get(FIXED, {}).get("f1"),
            "fixed_rec": d.get("all_scores", {}).get(FIXED, {}).get("rec"),
            "fixed_fpr": d.get("all_scores", {}).get(FIXED, {}).get("fpr"),
            "n_pos": d.get("n_test_pos"),
            "n_neg": d.get("n_test_neg"),
            "rules": list(d.get("all_scores", {}).keys()),
        }
    return runs


def gap(runs, tag, seeds, key):
    rows = []
    for s in seeds:
        a = runs.get(("A", s, tag))
        dd = runs.get(("D", s, tag))
        if not a or not dd:
            continue
        va, vd = a.get(key), dd.get(key)
        if va is None or vd is None:
            continue
        rows.append({"seed": s, "A": round(va, 4), "D": round(vd, 4), "gap": round(vd - va, 4)})
    if not rows:
        return None
    gs = [r["gap"] for r in rows]
    return {
        "n": len(rows),
        "rows": rows,
        "mean_gap": round(st.mean(gs), 4),
        "min": round(min(gs), 4),
        "max": round(max(gs), 4),
        "n_pos": sum(1 for g in gs if g > 0),
    }


def main():
    runs = load_runs()
    res = {"fixed_rule": FIXED, "available": {}, "gaps": {}}

    # 规则分布
    rules = {}
    for (arm, seed, tag), r in sorted(runs.items()):
        rules.setdefault(tag, {}).setdefault(arm, []).append(r["best_rule"])
    res["natural_best_rules"] = rules

    for tag in ("global", "cond", "fixed99"):
        for arm in ("A", "D"):
            ks = sorted([k for k in runs if k[0] == arm and k[2] == tag], key=lambda x: x[1])
            res["available"][f"{arm}_{tag}"] = [k[1] for k in ks]

    seeds_by_tag = {}
    for tag in ("global", "cond", "fixed99"):
        seeds_by_tag[tag] = sorted({s for (a, s, t) in runs if t == tag})

    for tag, seeds in seeds_by_tag.items():
        res["gaps"][tag] = {
            "seeds": seeds,
            "natural_best_c8": gap(runs, tag, seeds, "best_c8"),
            "fixed_rule_c8": gap(runs, tag, seeds, "fixed_c8"),
            "fixed_rule_c5": gap(runs, tag, seeds, "fixed_c5"),
            "A_fixed_c8": round(st.mean([runs[("A", s, tag)]["fixed_c8"] for s in seeds
                                        if ("A", s, tag) in runs and runs[("A", s, tag)]["fixed_c8"] is not None]), 4)
            if any(("A", s, tag) in runs for s in seeds) else None,
            "D_fixed_c8": round(st.mean([runs[("D", s, tag)]["fixed_c8"] for s in seeds
                                        if ("D", s, tag) in runs and runs[("D", s, tag)]["fixed_c8"] is not None]), 4)
            if any(("D", s, tag) in runs for s in seeds) else None,
        }

    # 汇总比较
    g = res["gaps"]
    summary = {}
    for tag in ("global", "cond", "fixed99"):
        if tag not in g:
            continue
        nb = g[tag]["natural_best_c8"]
        fr = g[tag]["fixed_rule_c8"]
        summary[tag] = {
            "natural_best_mean": nb["mean_gap"] if nb else None,
            "fixed_rule_mean": fr["mean_gap"] if fr else None,
            "n": fr["n"] if fr else 0,
        }
    res["summary_gap_c8"] = summary
    if summary.get("cond", {}).get("fixed_rule_mean") and summary.get("global", {}).get("fixed_rule_mean"):
        ratio = summary["cond"]["fixed_rule_mean"] / summary["global"]["fixed_rule_mean"]
        res["ratio_cond_vs_global_fixed_rule"] = round(ratio, 3)
    if summary.get("cond", {}).get("natural_best_mean") and summary.get("global", {}).get("natural_best_mean"):
        ratio2 = summary["cond"]["natural_best_mean"] / summary["global"]["natural_best_mean"]
        res["ratio_cond_vs_global_natural_best"] = round(ratio2, 3)

    # 单 run 明细
    res["runs"] = {f"{a}_s{s}_{t}": v for (a, s, t), v in sorted(runs.items())}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("natural_best_rules", "summary_gap_c8",
                                          "ratio_cond_vs_global_fixed_rule",
                                          "ratio_cond_vs_global_natural_best")},
                     ensure_ascii=False, indent=2))
    for tag in ("global", "cond", "fixed99"):
        if tag in g:
            print(f"\n[{tag}] fixed-rule c8 gap rows: {g[tag]['fixed_rule_c8']}")
            print(f"[{tag}] natural-best c8 gap rows: {g[tag]['natural_best_c8']}")


if __name__ == "__main__":
    main()
