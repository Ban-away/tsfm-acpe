# -*- coding: utf-8 -*-
"""t8 G6 统计：INTERP/EXTRAP 分别报告（不合并）。
预注册族（G6 README）：G6I-F / G6E-F = 组内 full vs nofilm/scale/shift（区域paper5_full，Holm3）。
CTRL 配对差（重训−CTRL，区域auc_late）为描述性；阈值稳定性/探针响应/逐机组必报。"""
import json, os
import numpy as np
from scipy import stats

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G6_unseen_conditions"
SEEDS = [42, 123, 456, 789, 2024]
ARMS = ["full", "nofilm", "scale", "shift"]

def load_ps(tag):
    p = f"{OUT}/per_seed/{tag}.json"
    if os.path.exists(p):
        return json.load(open(p)), "ok"
    f = f"{OUT}/per_seed/{tag}.FAILED.json"
    if os.path.exists(f):
        return json.load(open(f)), "failed"
    return None, "missing"

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = [0.0] * m; prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, (m - rank) * pvals[idx]); adj[idx] = min(1.0, prev)
    return adj

ctrl = json.load(open(f"{OUT}/summary/g6_ctrl_eval.json"))
data = {}; failures = {}; missing = []
for grp in ["interp", "extrap"]:
    G = grp.upper()
    data[G] = {}
    for arm in ARMS:
        data[G][arm] = {}
        for s in SEEDS:
            ps, st = load_ps(f"g6_{grp}_{arm}_s{s}")
            if st == "ok":
                data[G][arm][s] = ps
            elif st == "failed":
                data[G][arm][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch")}
                failures[f"g6_{grp}_{arm}_s{s}"] = ps.get("diverged_epoch")
            else:
                missing.append(f"g6_{grp}_{arm}_s{s}")
if missing:
    raise SystemExit(f"MISSING {len(missing)} runs: {missing[:5]}... 队列未完成，拒绝出统计")

summary = {"experiment": "G6_unseen_conditions", "primary_metric": "region paper5_full@max_P99",
           "secondary": "full-test paper5_full; region auc_late", "seeds": SEEDS,
           "failures": failures, "groups": {}}

def arm_region_stats(G, arm):
    avail = [s for s in SEEDS if not data[G][arm][s].get("diverged")]
    out = {"n_available": len(avail)}
    for k in ["paper5_full", "auc_late", "auc_full", "pr_auc_full", "f1", "fpr"]:
        v = np.array([data[G][arm][s]["primary_metrics"][k] for s in avail])
        out[k] = {"per_seed": {str(s): (float(data[G][arm][s]["primary_metrics"][k]) if s in avail else "DIV") for s in SEEDS},
                  "mean": float(v.mean()) if len(v) else None,
                  "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None}
    th = np.array([data[G][arm][s]["threshold_p99_value"] for s in avail])
    out["threshold_p99"] = {"mean": float(th.mean()), "std_ddof1": float(th.std(ddof=1)) if len(th) > 1 else None,
                            "per_seed": {str(s): float(data[G][arm][s]["threshold_p99_value"]) for s in avail}}
    ft = np.array([data[G][arm][s]["full_test_metrics"]["paper5_full"] for s in avail])
    out["full_test_paper5_full_mean"] = float(ft.mean()) if len(ft) else None
    return out

def paired_region(G, a, b, metric="paper5_full"):
    seeds = [s for s in SEEDS if not data[G][a][s].get("diverged") and not data[G][b][s].get("diverged")]
    x = np.array([data[G][a][s]["primary_metrics"][metric] for s in seeds])
    y = np.array([data[G][b][s]["primary_metrics"][metric] for s in seeds])
    d = x - y
    rec = {"a": a, "b": b, "n": len(seeds), "mean_diff": float(d.mean()) if len(d) else None,
           "std_diff_ddof1": float(d.std(ddof=1)) if len(d) > 1 else None,
           "per_seed_diff": {str(s): float(v) for s, v in zip(seeds, d)},
           "direction_a_gt_b": int((d > 0).sum())}
    if len(seeds) >= 3:
        t, p = stats.ttest_rel(x, y); rec.update({"t": float(t), "df": len(seeds) - 1, "p_raw": float(p)})
    else:
        rec.update({"t": None, "p_raw": None, "descriptive_only": True})
    return rec

for G in ["INTERP", "EXTRAP"]:
    grp = G.lower()
    g = {"arms": {arm: arm_region_stats(G, arm) for arm in ARMS},
         "diverged_count": {arm: sum(1 for s in SEEDS if data[G][arm][s].get("diverged")) for arm in ARMS}}
    fam = [paired_region(G, "full", a) for a in ["nofilm", "scale", "shift"]]
    testable = [c for c in fam if c.get("p_raw") is not None]
    for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
        c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
    for c in fam:
        c["family"] = f"G6{'I' if G=='INTERP' else 'E'}-F"; c.setdefault("p_holm", None)
    g["tests_full_vs_others"] = fam
    # CTRL 配对差（描述性）：重训 − CTRL，区域 auc_late
    ctrl_map = {"full": "full", "nofilm": "nofilm", "scale": "scale", "shift": "shift"}
    cd = {}
    for arm in ARMS:
        diffs = {}
        for s in SEEDS:
            if data[G][arm][s].get("diverged"):
                continue
            cval = ctrl[G][ctrl_map[arm]][str(s)]["auc_late"]
            diffs[str(s)] = float(data[G][arm][s]["primary_metrics"]["auc_late"] - cval)
        v = np.array(list(diffs.values()))
        cd[arm] = {"per_seed_diff_retrained_minus_CTRL_auc_late": diffs,
                   "mean": float(v.mean()) if len(v) else None,
                   "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                   "note": "描述性；CTRL=全预算参照，差值含留出训练窗减少的固有代价"}
    g["ctrl_paired_diff_descriptive"] = cd
    # 逐机组 breakdown（max_P99 区域）
    pu = {}
    for arm in ARMS:
        pu[arm] = {}
        for s in SEEDS:
            if data[G][arm][s].get("diverged"):
                continue
            pu[arm][str(s)] = data[G][arm][s]["per_unit_region"]
    g["per_unit_region"] = pu
    # 探针响应分区摘要（film臂）
    probe = {}
    for arm in ["full", "scale", "shift"]:
        cells = None
        for s in SEEDS:
            if not data[G][arm][s].get("diverged") and data[G][arm][s].get("probe_grid"):
                cells = data[G][arm][s]["probe_grid"]; break
        if cells:
            def zone(c):
                if G == "INTERP" and 22000 <= c["alt"] < 24000 and 0.60 <= c["mach"] < 0.65:
                    return "held_region"
                if G == "EXTRAP" and c["alt"] >= 29000:
                    return "held_region"
                return "outside"
            key = "gamma_mean" if arm in ("full", "scale") else "delta_mean"
            held = [c[key] for c in cells if zone(c) == "held_region" and key in c]
            out = [c[key] for c in cells if zone(c) == "outside" and key in c]
            probe[arm] = {"held_region_mean": float(np.mean(held)) if held else None,
                          "outside_mean": float(np.mean(out)) if out else None,
                          "n_held_cells": len(held)}
    g["probe_zone_summary"] = probe
    summary["groups"][G] = g

json.dump(summary, open(f"{OUT}/summary/g6_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G6 未见工况插值/外推 —— 分组汇总（区域 paper5_full@max_P99）", "",
         "> INTERP/EXTRAP 分别报告不合并；CTRL 复用 G1 四臂 0 新训练；训练窗减 5.1%/14.0% 为留出固有代价。",
         f"> 发散记录：{json.dumps(failures, ensure_ascii=False)}", ""]
for G in ["INTERP", "EXTRAP"]:
    g = summary["groups"][G]
    lines += [f"## {G}", "", "| 臂 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1) | 全测试集mean |",
              "|---|" + "---|" * (len(SEEDS) + 2)]
    for arm in ARMS:
        st = g["arms"][arm]["paper5_full"]
        row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
        ms = f"{st['mean']:.4f}±{st['std_ddof1']:.4f} (n={g['arms'][arm]['n_available']})" if st['mean'] is not None else "NA"
        ft = g["arms"][arm]["full_test_paper5_full_mean"]
        lines.append(f"| {arm} | " + " | ".join(row) + f" | {ms} | {ft:.4f} |" if ft is not None else f"| {arm} | " + " | ".join(row) + f" | {ms} | NA |")
    lines += ["", f"### {G} 组内 full vs 其他（Holm3，区域paper5_full）", "",
              "| 比较 | n | 均值差 | p原始 | p_Holm | 显著 |", "|---|---|---|---|---|---|"]
    for c in g["tests_full_vs_others"]:
        f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
        lines.append(f"| full vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c.get('p_raw'))} | {f(c.get('p_holm'))} "
                     f"| {'是' if c.get('significant_holm_0.05') else ('否' if c.get('significant_holm_0.05') is False else '—')} |")
    lines += ["", f"### {G} CTRL 配对差（重训−CTRL，区域auc_late，描述性）", "",
              "| 臂 | 均值差 | 差std |", "|---|---|---|"]
    for arm in ARMS:
        cd = g["ctrl_paired_diff_descriptive"][arm]
        f = lambda v: (format(v, "+.4f") if v is not None else "—")
        lines.append(f"| {arm} | {f(cd['mean'])} | {f(cd['std_ddof1'])} |")
    lines += ["", f"### {G} 探针响应分区（γ/δ均值）", "",
              "| 臂 | 留出区 | 区外 |", "|---|---|---|"]
    for arm, p in g["probe_zone_summary"].items():
        lines.append(f"| {arm} | {p['held_region_mean']:.4f} | {p['outside_mean']:.4f} |" if p['held_region_mean'] is not None else f"| {arm} | — | — |")
    lines.append("")
lines += ["> 外推仅覆盖高度边界（alt≥29000ft），不推广任意未见工况；插值/外推分别报告。",
          "> CTRL full/no 工作点不可复算（E3 未归档验证分数），仅排序指标；scale/shift 工作点可算。"]
open(f"{OUT}/summary/g6_group_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g6_summary.json + g6_group_table.md")
print("STATS_DONE")
