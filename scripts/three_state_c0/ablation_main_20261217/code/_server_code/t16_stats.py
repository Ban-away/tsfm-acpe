# -*- coding: utf-8 -*-
"""t16 统计：核定标签重评分（npz只读）+ 组内full vs nofilm + G6-vs-matched归因对比。
预注册 T16_PROTOCOL.md。区域指标与G6同口径(paper5_full=composite5)。"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/T16_matched"
G6 = f"{ROOT}/G6_unseen_conditions"
SEEDS = [42, 123, 456, 789, 2024]
ARMS = ["full", "nofilm"]
lab = np.load(f"{G6}/label_correction/corrected_labels.npz")
Y, YL = lab["y"], lab["yl"]
UNITS_ARR = lab["units"]
g6sum = json.load(open(f"{G6}/summary/g6_summary.json"))

def load(grp, arm, s):
    p = f"{OUT}/per_seed/t16_{grp}_{arm}_s{s}.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if j.get("converged"):
            return j
    if os.path.exists(f"{OUT}/per_seed/t16_{grp}_{arm}_s{s}.FAILED.json"):
        return {"diverged": True}
    return None

data = {g: {a: {s: load(g, a, s) for s in SEEDS} for a in ARMS} for g in ["interp", "extrap"]}
missing = [f"{g}/{a}/s{s}" for g in data for a in ARMS for s in SEEDS if data[g][a][s] is None]
if missing:
    raise SystemExit(f"MISSING {missing} — 队列未完成")

def rescore(grp, arm, s):
    j = data[grp][arm][s]
    z = np.load(j["raw_score_path"])
    assert np.array_equal(z["units"], UNITS_ARR)
    reg = z["region"]
    thr = j["threshold_p99_value"]
    ev = p1a_eval.full_eval(z["scores"], z["val_scores"], Y, YL, UNITS_ARR)
    # 区域子集（与G6同区域）
    cm = p1a_eval.confusion(z["scores"][reg], Y[reg], thr)
    aa = p1a_eval.aucs_aps(z["scores"][reg], Y[reg], YL[reg])
    comp = p1a_eval.composite5(cm["precision"], cm["f1"], cm["fpr"], aa["ap_full"], aa["auc_late"])
    return {"region_composite5": comp, "region_auc_late": aa["auc_late"],
            "region_f1": cm["f1"], "region_fpr": cm["fpr"],
            "full_composite5": ev["composite5"], "threshold": thr}

def holm(p):
    m = len(p); order = np.argsort(p); adj = [0.0] * m; prev = 0.0
    for r, i in enumerate(order):
        prev = max(prev, (m - r) * p[i]); adj[i] = min(1.0, prev)
    return adj

summary = {"experiment": "T16_matched", "label_version": "corrected_20261218 (npz只读重评分)",
           "drop_seed": 20261219, "groups": {}}
for grp in ["interp", "extrap"]:
    G = grp.upper()
    g = {"arms": {}, "full_vs_nofilm": None, "g6_vs_matched_attribution": {}}
    rc = {a: {s: rescore(grp, a, s) for s in SEEDS if not data[grp][a][s].get("diverged")} for a in ARMS}
    for a in ARMS:
        ss = sorted(rc[a])
        comp = [rc[a][s]["region_composite5"] for s in ss]
        al = [rc[a][s]["region_auc_late"] for s in ss if rc[a][s]["region_auc_late"] is not None]
        g["arms"][a] = {"n": len(ss),
                        "region_composite5_mean": float(np.mean(comp)) if comp else None,
                        "region_composite5_std_ddof1": float(np.std(comp, ddof=1)) if len(comp) > 1 else None,
                        "region_composite5_per_seed": {str(s): rc[a][s]["region_composite5"] for s in ss},
                        "region_auc_late_mean": float(np.mean(al)) if al else None,
                        "diverged_seeds": [s for s in SEEDS if data[grp][a][s].get("diverged")]}
    # full vs nofilm 配对
    seeds = [s for s in SEEDS if s in rc["full"] and s in rc["nofilm"]]
    if len(seeds) >= 2:
        x = np.array([rc["full"][s]["region_composite5"] for s in seeds])
        y = np.array([rc["nofilm"][s]["region_composite5"] for s in seeds])
        d = x - y; t, p = stats.ttest_rel(x, y)
        g["full_vs_nofilm"] = {"n": len(seeds), "mean_diff": float(d.mean()),
                               "std_diff": float(d.std(ddof=1)), "t": float(t), "p_raw": float(p),
                               "per_seed_diff": {str(s): float(v) for s, v in zip(seeds, d)}}
    # G6 vs matched 归因（同臂同种子区域auc_late差：G6 - matched）
    for a in ARMS:
        g6al = g6sum["groups"][G]["arms"][a]["region"]["auc_late"]["per_seed"]
        diffs = {}
        for s in SEEDS:
            if s in rc[a] and str(s) in g6al and isinstance(g6al[str(s)], float) and rc[a][s]["region_auc_late"] is not None:
                diffs[str(s)] = float(g6al[str(s)] - rc[a][s]["region_auc_late"])
        v = np.array(list(diffs.values()))
        g["g6_vs_matched_attribution"][a] = {
            "per_seed_diff_G6_minus_matched_auc_late": diffs,
            "mean": float(v.mean()) if len(v) else None,
            "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
            "interpretation": "≈0→效应主要来自数据减少；G6显著更低→分布变化(未见工况)额外损害"}
    summary["groups"][G] = g

json.dump(summary, open(f"{OUT}/summary/t16_summary.json", "w"), ensure_ascii=False, indent=1)
lines = ["# t16 匹配删窗参照 —— 核定标签重评分（区域 composite5@验证P99）", "",
         "> 随机删窗seed20261219（INTERP109/EXTRAP299），G6一致旧标签+区域评测；归因G6区域留出 vs 匹配随机删。", ""]
for G in ["INTERP", "EXTRAP"]:
    g = summary["groups"][G]
    lines += [f"## {G}", "", "| 臂 | n | 区域composite5 mean±std | 区域auc_late |", "|---|---|---|---|"]
    for a in ARMS:
        s = g["arms"][a]
        ms = f"{s['region_composite5_mean']:.4f}±{s['region_composite5_std_ddof1']:.4f}" if s['region_composite5_mean'] is not None else "NA"
        lines.append(f"| {a} | {s['n']} | {ms} | {s['region_auc_late_mean']:.4f} |" if s['region_auc_late_mean'] is not None else f"| {a} | {s['n']} | {ms} | NA |")
    fv = g["full_vs_nofilm"]
    if fv:
        lines += ["", f"full vs nofilm: n={fv['n']} Δ={fv['mean_diff']:+.4f} t={fv['t']:.3f} p={fv['p_raw']:.4f}"]
    lines += ["", f"### {G} G6−matched 归因（区域auc_late差，描述性）", "", "| 臂 | 均值差 | 差std |", "|---|---|---|"]
    for a in ARMS:
        at = g["g6_vs_matched_attribution"][a]
        f = lambda v: (format(v, "+.4f") if v is not None else "—")
        lines.append(f"| {a} | {f(at['mean'])} | {f(at['std_ddof1'])} |")
    lines.append("")
lines += ["> ≈0→G6效应主要来自数据减少；G6显著更低→未见工况分布变化额外损害。统计量范围差异见T16_PROTOCOL限制。"]
open(f"{OUT}/summary/t16_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved t16_summary.json + t16_table.md")
print("STATS_DONE")
