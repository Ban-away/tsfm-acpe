# -*- coding: utf-8 -*-
"""t8 G6 统计（核定标签重评分版，2026-12-18 captain 指令）。
标签定论：训练/验证标签0变化→预测/阈值有效无需重训；测试标签444窗纠正。
本脚本从 npz 分数 + label_correction/corrected_labels.npz 重评分（npz只读不改），
old/old_late 重算值保留作历史对照，并与 per_seed 旧指标交叉核对。
族：G6I-F/G6E-F = 组内 full vs nofilm/scale/shift（区域paper5_full，Holm3）。
CTRL配对差（重训−CTRL，区域auc_late，核定标签）描述性。分母必报（u14两区0窗、u15外推仅2健康窗）。"""
import json, os
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G6_unseen_conditions"
SEEDS = [42, 123, 456, 789, 2024]
ARMS = ["full", "nofilm", "scale", "shift"]
UNITS = [11, 14, 15, 20]
SPEC = json.load(open("/root/autodl-tmp/logs_results/g6_condition_audit/g6_splits.json"))
# 保留窗数动态取自固定划分json（逐机组和），避免硬编码漂移
N_TRAIN = {G: sum(v["n_train"] for v in SPEC["groups"][G]["per_unit"].values()) for G in ["INTERP", "EXTRAP"]}
N_VAL = {G: sum(v["n_val"] for v in SPEC["groups"][G]["per_unit"].values()) for G in ["INTERP", "EXTRAP"]}
# 跨界窗数（保留窗含区域内瞬时点）：auditor t7补记核定值（INTERP 14、EXTRAP 57），来源g6_input_check/划分方案补记
CROSS_BOUNDARY = {"INTERP": 14, "EXTRAP": 57}

lab = np.load(f"{OUT}/label_correction/corrected_labels.npz")
Y, YL = lab["y"], lab["yl"]
OLD, OLD_LATE = lab["old"], lab["old_late"]
UNITS_ARR, WT_ARR = lab["units"], lab["wt"]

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

def metrics_at(scores, y, yl, thr):
    pred = (scores > thr).astype(int)
    f1 = f1_score(y, pred, zero_division=0); prec = precision_score(y, pred, zero_division=0)
    rec = recall_score(y, pred, zero_division=0)
    fpr = float(np.mean(scores[~y] > thr)) if (~y).sum() > 0 else 0.0
    # 无正例/无负例 → 不可定义量记 NA(None) 并注明分母（captain P1-A细则5）
    auc_l = roc_auc_score(yl, scores) if len(np.unique(yl)) > 1 else None
    auc_f = roc_auc_score(y, scores) if len(np.unique(y)) > 1 else None
    pr_f = average_precision_score(y, scores) if len(np.unique(y)) > 1 else None
    p5 = (f1 + pr_f + auc_l + prec + (1 - fpr)) / 5 if (pr_f is not None and auc_l is not None) else None
    return {"f1": float(f1), "prec": float(prec), "rec": float(rec), "fpr": float(fpr),
            "auc_late": float(auc_l) if auc_l is not None else None,
            "auc_full": float(auc_f) if auc_f is not None else None,
            "pr_auc_full": float(pr_f) if pr_f is not None else None,
            "paper5_full": float(p5) if p5 is not None else None,
            "n": int(len(scores)), "n_anom": int(y.sum()), "n_healthy": int((~y).sum())}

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
                z = np.load(ps["raw_score_path"])
                assert np.array_equal(z["units"], UNITS_ARR) and np.array_equal(z["wt"], WT_ARR), f"{grp}/{arm}/s{s} 窗序与核定标签不一致"
                thr = ps["threshold_p99_value"]
                reg = z["region"]
                rec = {"threshold_p99_value": thr,
                       "region": metrics_at(z["scores"][reg], Y[reg], YL[reg], thr),
                       "full": metrics_at(z["scores"], Y, YL, thr),
                       "region_old": metrics_at(z["scores"][reg], OLD[reg], OLD_LATE[reg], thr),
                       "full_old": metrics_at(z["scores"], OLD, OLD_LATE, thr),
                       "probe_grid": ps.get("probe_grid"),
                       "train_seconds": ps["train_seconds"]}
                # 交叉核对：old重算 应≈ per_seed旧指标（旧标签口径）
                old_ps = ps["primary_metrics"]["paper5_full"]
                assert abs(rec["region_old"]["paper5_full"] - old_ps) < 1e-6, f"old重算与per_seed不符: {grp}/{arm}/s{s}"
                # 逐机组（核定标签）
                pu = {}
                for u in UNITS:
                    um = (UNITS_ARR == u) & reg
                    if um.sum() == 0:
                        pu[str(u)] = {"n": 0, "n_anom": 0, "n_healthy": 0, "note": "该区域无此机组窗"}
                        continue
                    pu[str(u)] = metrics_at(z["scores"][um], Y[um], YL[um], thr)
                rec["per_unit_region"] = pu
                data[G][arm][s] = rec
            elif st == "failed":
                data[G][arm][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch")}
                failures[f"g6_{grp}_{arm}_s{s}"] = ps.get("diverged_epoch")
            else:
                missing.append(f"g6_{grp}_{arm}_s{s}")
if missing:
    raise SystemExit(f"MISSING {len(missing)} runs: {missing[:5]}... 队列未完成，拒绝出统计")

summary = {"experiment": "G6_unseen_conditions",
           "label_version": "corrected_20261218 (复核windows.csv; 训练/验证0变化, 测试444窗y纠正/222窗yl纠正)",
           "primary_metric": "region paper5_full@max_P99 (核定标签重评分, npz只读)",
           "historical": "old/old_late 重算保留作历史对照, 与per_seed旧指标交叉核对PASS",
           "seeds": SEEDS, "failures": failures, "groups": {}}

def arm_stats(G, arm, scope):
    avail = [s for s in SEEDS if not data[G][arm][s].get("diverged")]
    out = {"n_available": len(avail)}
    for k in ["paper5_full", "auc_late", "auc_full", "pr_auc_full", "f1", "fpr"]:
        vals = {s: data[G][arm][s][scope][k] for s in avail}
        vv = [x for x in vals.values() if x is not None]
        v = np.array(vv, dtype=float)
        out[k] = {"per_seed": {str(s): (float(vals[s]) if s in avail and vals[s] is not None else ("DIV" if s not in avail else "NA")) for s in SEEDS},
                  "mean": float(v.mean()) if len(v) else None,
                  "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None}
    th = np.array([data[G][arm][s]["threshold_p99_value"] for s in avail])
    out["threshold_p99"] = {"mean": float(th.mean()), "per_seed": {str(s): float(data[G][arm][s]["threshold_p99_value"]) for s in avail}}
    return out

def paired(G, a, b, scope="region", metric="paper5_full"):
    seeds = [s for s in SEEDS if not data[G][a][s].get("diverged") and not data[G][b][s].get("diverged")]
    seeds = [s for s in seeds if data[G][a][s][scope][metric] is not None and data[G][b][s][scope][metric] is not None]
    x = np.array([data[G][a][s][scope][metric] for s in seeds])
    y = np.array([data[G][b][s][scope][metric] for s in seeds])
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
    g = {"arms": {arm: {"region": arm_stats(G, arm, "region"), "full": arm_stats(G, arm, "full"),
                        "region_old_history": arm_stats(G, arm, "region_old")} for arm in ARMS},
         "diverged_count": {arm: sum(1 for s in SEEDS if data[G][arm][s].get("diverged")) for arm in ARMS},
         "descriptive_only_arms": [arm for arm in ARMS
                                   if sum(1 for s in SEEDS if not data[G][arm][s].get("diverged")) <= 1
                                   or sum(1 for s in SEEDS if data[G][arm][s].get("diverged")) >= 2],
         "scope_limitation": f"结论仅限窗口平均工况：保留窗中INTERP {CROSS_BOUNDARY['INTERP']}/{N_TRAIN['INTERP']}、EXTRAP {CROSS_BOUNDARY['EXTRAP']}/{N_TRAIN['EXTRAP']}窗含区域内瞬时点（auditor核定），不得声称逐点隔离（文档§3.2）；逐点隔离需另建协议（t18）",
         "train_val_counts": {G: {"train": N_TRAIN[G], "val": N_VAL[G]} for G in ["INTERP", "EXTRAP"]},
         "small_sample_units": "u14两区域0窗；u15 EXTRAP仅2健康窗——逐机组明细必报分母，小样本机组结论降级描述性"}
    fam = [paired(G, "full", a) for a in ["nofilm", "scale", "shift"]]
    testable = [c for c in fam if c.get("p_raw") is not None]
    for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
        c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
    for c in fam:
        c["family"] = f"G6{'I' if G=='INTERP' else 'E'}-F"; c.setdefault("p_holm", None)
    g["tests_full_vs_others"] = fam
    cd = {}
    for arm in ARMS:
        diffs = {}
        for s in SEEDS:
            if data[G][arm][s].get("diverged"):
                continue
            crec = ctrl[G][arm][str(s)]
            if "auc_late" not in crec:
                continue   # CTRL该种子发散无分数（shift s42）
            rv = data[G][arm][s]["region"]["auc_late"]
            if rv is None:
                continue
            diffs[str(s)] = float(rv - crec["auc_late"])
        v = np.array(list(diffs.values()))
        cd[arm] = {"per_seed_diff_retrained_minus_CTRL_auc_late": diffs,
                   "mean": float(v.mean()) if len(v) else None,
                   "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                   "note": "描述性；CTRL=全预算参照（核定标签），差值含留出训练窗减少的固有代价"}
    g["ctrl_paired_diff_descriptive"] = cd
    g["per_unit_region"] = {arm: {str(s): data[G][arm][s]["per_unit_region"] for s in SEEDS
                                  if not data[G][arm][s].get("diverged")} for arm in ARMS}
    probe = {}
    for arm in ["full", "scale", "shift"]:
        cells = next((data[G][arm][s]["probe_grid"] for s in SEEDS
                      if not data[G][arm][s].get("diverged") and data[G][arm][s].get("probe_grid")), None)
        if cells:
            def zone(c):
                if G == "INTERP" and 22000 <= c["alt"] < 24000 and 0.60 <= c["mach"] < 0.65:
                    return "held"
                if G == "EXTRAP" and c["alt"] >= 29000:
                    return "held"
                return "out"
            key = "gamma_mean" if arm in ("full", "scale") else "delta_mean"
            held = [c[key] for c in cells if zone(c) == "held" and key in c]
            out = [c[key] for c in cells if zone(c) == "out" and key in c]
            probe[arm] = {"held_region_mean": float(np.mean(held)) if held else None,
                          "outside_mean": float(np.mean(out)) if out else None, "n_held_cells": len(held)}
    g["probe_zone_summary"] = probe
    summary["groups"][G] = g

json.dump(summary, open(f"{OUT}/summary/g6_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G6 未见工况插值/外推 —— 分组汇总（核定标签重评分，区域 paper5_full@max_P99）", "",
         "> 标签：复核 windows.csv 核定版（测试444窗y/222窗yl纠正；训练/验证0变化→预测/阈值有效）。npz只读。",
         "> old/old_late 历史对照见 g6_summary.json *_old_history；与per_seed旧指标交叉核对PASS。",
         f"> 发散记录：{json.dumps(failures, ensure_ascii=False)}", ""]
for G in ["INTERP", "EXTRAP"]:
    g = summary["groups"][G]
    lines += [f"## {G}（核定标签）", "",
              "| 臂 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1) | 全测试集mean |",
              "|---|" + "---|" * (len(SEEDS) + 2)]
    for arm in ARMS:
        st = g["arms"][arm]["region"]["paper5_full"]
        row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
        ms = f"{st['mean']:.4f}±{st['std_ddof1']:.4f} (n={g['arms'][arm]['region']['n_available']})" if st['mean'] is not None else "NA"
        ft = g["arms"][arm]["full"]["paper5_full"]["mean"]
        lines.append(f"| {arm} | " + " | ".join(row) + f" | {ms} | " + (f"{ft:.4f} |" if ft is not None else "NA |"))
    lines += ["", f"### {G} 组内 full vs 其他（Holm3，核定区域paper5_full）", "",
              "| 比较 | n | 均值差 | p原始 | p_Holm | 显著 |", "|---|---|---|---|---|---|"]
    for c in g["tests_full_vs_others"]:
        f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
        lines.append(f"| full vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c.get('p_raw'))} | {f(c.get('p_holm'))} "
                     f"| {'是' if c.get('significant_holm_0.05') else ('否' if c.get('significant_holm_0.05') is False else '—')} |")
    lines += ["", f"### {G} CTRL 配对差（重训−CTRL，核定区域auc_late，描述性）", "",
              "| 臂 | 均值差 | 差std |", "|---|---|---|"]
    for arm in ARMS:
        cd = g["ctrl_paired_diff_descriptive"][arm]
        f = lambda v: (format(v, "+.4f") if v is not None else "—")
        lines.append(f"| {arm} | {f(cd['mean'])} | {f(cd['std_ddof1'])} |")
    lines += ["", f"### {G} 区域分母（核定，g6_label_check.csv）", ""]
    import pandas as pd
    gc = pd.read_csv(f"{OUT}/label_correction/g6_label_check.csv")
    gcr = gc[(gc["region"] == G) & (gc["unit"] > 0)]
    lines += ["| 机组 | n | 异常y | 晚段late | 健康分母 |", "|---|---|---|---|---|"]
    for _, r in gcr.iterrows():
        lines.append(f"| u{int(r['unit'])} | {int(r['n'])} | {int(r['y'])} | {int(r['late'])} | {int(r['n'])-int(r['y'])} |")
    lines += ["", f"### {G} 探针响应分区（γ/δ均值）", "", "| 臂 | 留出区 | 区外 |", "|---|---|---|"]
    for arm, p in g["probe_zone_summary"].items():
        lines.append(f"| {arm} | {p['held_region_mean']:.4f} | {p['outside_mean']:.4f} |" if p['held_region_mean'] is not None else f"| {arm} | — | — |")
    lines.append("")
lines += [f"> **结论仅限窗口平均工况**：保留窗中INTERP {CROSS_BOUNDARY['INTERP']}/{N_TRAIN['INTERP']}、EXTRAP {CROSS_BOUNDARY['EXTRAP']}/{N_TRAIN['EXTRAP']}窗含区域内瞬时点（auditor核定），不得声称逐点隔离（文档§3.2）。",
          f"> 保留窗数（固定划分json逐机组和）：INTERP train {N_TRAIN['INTERP']}/val {N_VAL['INTERP']}；EXTRAP train {N_TRAIN['EXTRAP']}/val {N_VAL['EXTRAP']}。",
          "> 外推仅覆盖高度边界（alt≥29000ft），不推广任意未见工况；插值/外推分别报告不合并。",
          "> u14 两区域0窗；u15 EXTRAP 仅2健康窗（FPR分母极小）——小样本机组结论降级描述性；CTRL full/no 工作点不可复算（E3未归档验证分数），仅排序指标。",
          "> 训练窗减5.1%/14.0%为留出固有代价；主配置综合分纠正后0.9231（复核paired.csv为准）。"]
open(f"{OUT}/summary/g6_group_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g6_summary.json + g6_group_table.md (核定标签重评分)")
print("STATS_DONE")
