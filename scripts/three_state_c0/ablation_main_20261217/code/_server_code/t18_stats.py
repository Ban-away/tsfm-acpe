# -*- coding: utf-8 -*-
"""t18 统计：核定标签重评分（npz只读）+ 组内full vs nofilm/scale/shift + G6-vs-t18逐点隔离对比。
预注册 T18_PROTOCOL.md。区域指标与G6同口径(composite5)。独立检验族不与G6窗均族合并。"""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1a_eval

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/T18_pointwise"; G6 = f"{ROOT}/G6_unseen_conditions"
SEEDS = [42, 123, 456, 789, 2024]
ARMS = ["full", "nofilm", "scale", "shift"]
lab = np.load(f"{G6}/label_correction/corrected_labels.npz")
Y, YL, UNITS_ARR = lab["y"], lab["yl"], lab["units"]
g6sum = json.load(open(f"{G6}/summary/g6_summary.json"))

def load(grp, arm, s):
    p = f"{OUT}/per_seed/t18_{grp}_{arm}_s{s}.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if j.get("converged"):
            return j
    if os.path.exists(f"{OUT}/per_seed/t18_{grp}_{arm}_s{s}.FAILED.json"):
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
    reg = z["region"]; thr = j["threshold_p99_value"]
    cm = p1a_eval.confusion(z["scores"][reg], Y[reg], thr)
    aa = p1a_eval.aucs_aps(z["scores"][reg], Y[reg], YL[reg])
    comp = p1a_eval.composite5(cm["precision"], cm["f1"], cm["fpr"], aa["ap_full"], aa["auc_late"])
    ev = p1a_eval.full_eval(z["scores"], z["val_scores"], Y, YL, UNITS_ARR)
    return {"region_composite5": comp, "region_auc_late": aa["auc_late"],
            "region_f1": cm["f1"], "region_fpr": cm["fpr"], "full_composite5": ev["composite5"],
            "n_dropped": (j.get("pointwise_drop") or {}).get("n_dropped")}

def holm(p):
    m = len(p); order = np.argsort(p); adj = [0.0] * m; prev = 0.0
    for r, i in enumerate(order):
        prev = max(prev, (m - r) * p[i]); adj[i] = min(1.0, prev)
    return adj

summary = {"experiment": "T18_pointwise", "label_version": "corrected_20261218 (npz只读重评分)",
           "criterion": "any_row_in_region (剔全部跨界窗)", "family": "T18-F independent (不合并G6窗均族)",
           "groups": {}}
for grp in ["interp", "extrap"]:
    G = grp.upper()
    rc = {a: {s: rescore(grp, a, s) for s in SEEDS if not data[grp][a][s].get("diverged")} for a in ARMS}
    g = {"arms": {}, "full_vs_others": [], "g6_vs_t18_attribution": {},
         "n_dropped": rc["full"][SEEDS[0]]["n_dropped"] if SEEDS[0] in rc["full"] else None}
    for a in ARMS:
        ss = sorted(rc[a]); comp = [rc[a][s]["region_composite5"] for s in ss]
        al = [rc[a][s]["region_auc_late"] for s in ss if rc[a][s]["region_auc_late"] is not None]
        g["arms"][a] = {"n": len(ss),
                        "region_composite5_mean": float(np.mean(comp)) if comp else None,
                        "region_composite5_std_ddof1": float(np.std(comp, ddof=1)) if len(comp) > 1 else None,
                        "region_composite5_per_seed": {str(s): rc[a][s]["region_composite5"] for s in ss},
                        "region_auc_late_mean": float(np.mean(al)) if al else None,
                        "diverged_seeds": [s for s in SEEDS if data[grp][a][s].get("diverged")]}
    tests = []
    for a in ["nofilm", "scale", "shift"]:
        seeds = [s for s in SEEDS if s in rc["full"] and s in rc[a]]
        if len(seeds) >= 2:
            x = np.array([rc["full"][s]["region_composite5"] for s in seeds])
            y = np.array([rc[a][s]["region_composite5"] for s in seeds])
            d = x - y; t, p = stats.ttest_rel(x, y)
            tests.append({"a": "full", "b": a, "n": len(seeds), "mean_diff": float(d.mean()),
                          "std_diff": float(d.std(ddof=1)), "t": float(t), "p_raw": float(p),
                          "per_seed_diff": {str(s): float(v) for s, v in zip(seeds, d)}})
    testable = [c for c in tests if c.get("p_raw") is not None and np.isfinite(c["p_raw"])]
    for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
        c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
    g["full_vs_others"] = tests
    for a in ARMS:
        g6al = g6sum["groups"][G]["arms"][a]["region"]["auc_late"]["per_seed"]
        diffs = {}
        for s in SEEDS:
            if s in rc[a] and str(s) in g6al and isinstance(g6al[str(s)], float) and rc[a][s]["region_auc_late"] is not None:
                diffs[str(s)] = float(g6al[str(s)] - rc[a][s]["region_auc_late"])
        v = np.array(list(diffs.values()))
        g["g6_vs_t18_attribution"][a] = {"per_seed_diff_G6_minus_t18_auc_late": diffs,
                                          "mean": float(v.mean()) if len(v) else None,
                                          "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None}
    summary["groups"][G] = g

os.makedirs(f"{OUT}/summary", exist_ok=True)
json.dump(summary, open(f"{OUT}/summary/t18_summary.json", "w"), ensure_ascii=False, indent=1)
lines = ["# t18 逐点隔离 —— 核定标签重评分（区域 composite5@验证P99，剔全部跨界窗）", "",
         "> 独立T18-F族（不合并G6窗均族）；G6−t18差≈0→窗均留出稳健，差异→口径依赖。", ""]
for G in ["INTERP", "EXTRAP"]:
    g = summary["groups"][G]
    lines += [f"## {G}（剔跨界窗 {g['n_dropped']}）", "", "| 臂 | n | 区域composite5 mean±std | 区域auc_late |", "|---|---|---|---|"]
    for a in ARMS:
        s = g["arms"][a]
        if s['region_composite5_mean'] is None:
            ms = "NA"
        elif s['region_composite5_std_ddof1'] is None:
            ms = f"{s['region_composite5_mean']:.4f}±NA(n=1)"
        else:
            ms = f"{s['region_composite5_mean']:.4f}±{s['region_composite5_std_ddof1']:.4f}"
        al = f"{s['region_auc_late_mean']:.4f}" if s['region_auc_late_mean'] is not None else "NA"
        lines.append(f"| {a} | {s['n']} | {ms} | {al} |")
    lines += ["", f"### {G} full vs others（Holm3）", "", "| 比较 | n | 均值差 | p原始 | p_Holm | 显著 |", "|---|---|---|---|---|---|"]
    for c in g["full_vs_others"]:
        f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
        lines.append(f"| full vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['p_raw'])} | {f(c.get('p_holm'))} | {'是' if c.get('significant_holm_0.05') else '否'} |")
    lines += ["", f"### {G} G6−t18 归因（区域auc_late差，描述性）", "", "| 臂 | 均值差 | 差std |", "|---|---|---|"]
    for a in ARMS:
        at = g["g6_vs_t18_attribution"][a]
        f = lambda v: (format(v, "+.4f") if v is not None else "—")
        lines.append(f"| {a} | {f(at['mean'])} | {f(at['std_ddof1'])} |")
    lines.append("")
open(f"{OUT}/summary/t18_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved t18_summary.json + t18_table.md")
print("STATS_DONE")
