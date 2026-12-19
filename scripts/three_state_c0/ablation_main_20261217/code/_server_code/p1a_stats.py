# -*- coding: utf-8 -*-
"""P1-A 统计（预注册 P1A_PROTOCOL.md）：P1A-F 两主比较 Holm2 + 精确符号检验 + 95%CI。
主指标 composite5@自身验证P99；共同收敛种子配对；发散保留不用零分；窗口不视作独立重复。"""
import json, os, glob
import numpy as np
from scipy import stats

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict"
SEEDS = [42, 123, 456, 789, 2024]
ARMS = ["full", "no", "cnnae"]

def comp(j):
    c = j.get("composite5")
    if c is None:
        c = (j.get("p1a_eval") or {}).get("composite5")
    return c

def load(arm, s):
    p = f"{OUT}/per_seed/p1a_{arm}_s{s}.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if j.get("converged") and comp(j) is not None:
            return j
    f = f"{OUT}/per_seed/p1a_{arm}_s{s}.FAILED.json"
    if os.path.exists(f):
        return {"diverged": True}
    return None

data = {a: {s: load(a, s) for s in SEEDS} for a in ARMS}
missing = [f"{a}_s{s}" for a in ARMS for s in SEEDS if data[a][s] is None]
if missing:
    raise SystemExit(f"MISSING {missing} — 队列未完成，拒绝出统计")

def holm(p):
    m = len(p); order = np.argsort(p); adj = [0.0] * m; prev = 0.0
    for r, i in enumerate(order):
        prev = max(prev, (m - r) * p[i]); adj[i] = min(1.0, prev)
    return adj

def paired(a, b):
    seeds = [s for s in SEEDS if not data[a][s].get("diverged") and not data[b][s].get("diverged")]
    x = np.array([comp(data[a][s]) for s in seeds])
    y = np.array([comp(data[b][s]) for s in seeds])
    d = x - y; n = len(seeds)
    rec = {"a": a, "b": b, "n": n, "seeds": seeds,
           "per_seed_diff": {str(s): float(v) for s, v in zip(seeds, d)},
           "mean_diff": float(d.mean()) if n else None,
           "std_diff_ddof1": float(d.std(ddof=1)) if n > 1 else None,
           "direction_a_gt_b": int((d > 0).sum())}
    if n >= 2:
        t, p = stats.ttest_rel(x, y)
        se = d.std(ddof=1) / np.sqrt(n)
        tc = stats.t.ppf(0.975, n - 1)
        rec.update({"t": float(t), "df": n - 1, "p_raw": float(p),
                    "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)]})
        sg = stats.binomtest(int((d > 0).sum()), n, 0.5, alternative="two-sided")
        rec["sign_test_p"] = float(sg.pvalue)
    else:
        rec.update({"t": None, "p_raw": None, "ci95": None, "sign_test_p": None, "note": "n<2 不估t"})
    return rec

F = [paired("full", "no"), paired("full", "cnnae")]
testable = [c for c in F if c.get("p_raw") is not None]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F:
    c["family"] = "P1A-F"; c.setdefault("p_holm", None)

def arm_summary(a):
    ss = [s for s in SEEDS if not data[a][s].get("diverged")]
    cv = [comp(data[a][s]) for s in ss]
    ev = [data[a][s]["p1a_eval"] for s in ss]
    return {"n": len(ss),
            "composite5_mean": float(np.mean(cv)) if cv else None,
            "composite5_std_ddof1": float(np.std(cv, ddof=1)) if len(cv) > 1 else None,
            "composite5_per_seed": {str(s): comp(data[a][s]) for s in ss},
            "auc_late_mean": float(np.mean([e["auc_late"] for e in ev if e["auc_late"] is not None])),
            "ap_full_mean": float(np.mean([e["ap_full"] for e in ev if e["ap_full"] is not None])),
            "unit_equal_weight_mean": float(np.mean([e["unit_equal_weight_composite5"] for e in ev if e["unit_equal_weight_composite5"] is not None])),
            "det_1pct_mean": float(np.mean([e["detection_1pct_fpr"]["detection_rate"] for e in ev if e["detection_1pct_fpr"]["detection_rate"] is not None])),
            "det_5pct_mean": float(np.mean([e["detection_5pct_fpr"]["detection_rate"] for e in ev if e["detection_5pct_fpr"]["detection_rate"] is not None])),
            "diverged_seeds": [s for s in SEEDS if data[a][s].get("diverged")]}

trad = {}
for name in ["mad", "pca", "knn", "lof", "ols"]:
    p = f"{OUT}/per_seed/p1a_{name}.json"
    if os.path.exists(p):
        j = json.load(open(p)); trad[name] = {"composite5": j["composite5"], "threshold_p99": j["p1a_eval"]["threshold_p99"]}

summary = {"experiment": "P1A_strict", "primary_metric": "composite5@own_val_P99",
           "label_version": "v2_hsrow_20261218", "stats_protocol": "strict train-window-only float64 population std",
           "arms": {a: arm_summary(a) for a in ARMS},
           "tests_P1A_F": F, "traditional_descriptive": trad,
           "note": "窗口序列相关不视作独立重复；统计单位=种子；发散保留日志不用零分；测试ROC工作点不反用部署阈值。"}
json.dump(summary, open(f"{OUT}/summary/p1a_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# P1-A 严格健康训练协议 —— 主结果（composite5@自身验证P99，v2标签）", "",
         "| 臂 | n | composite5 mean±std | 晚段AUC | 全段AP | 机组等权 | det@1%FPR | det@5%FPR |",
         "|---|---|---|---|---|---|---|---|"]
for a in ARMS:
    s = summary["arms"][a]
    ms = f"{s['composite5_mean']:.4f}±{s['composite5_std_ddof1']:.4f}" if s['composite5_mean'] is not None else "NA"
    lines.append(f"| {a} | {s['n']} | {ms} | {s['auc_late_mean']:.4f} | {s['ap_full_mean']:.4f} | "
                 f"{s['unit_equal_weight_mean']:.4f} | {s['det_1pct_mean']:.4f} | {s['det_5pct_mean']:.4f} |")
lines += ["", "## P1A-F 主族（Holm2，配对t+精确符号检验+95%CI）", "",
          "| 比较 | n | 均值差 | 差std | 95%CI | t | p原始 | p_Holm | 符号检验p | 显著 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for c in F:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    ci = f"[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]" if c.get("ci95") else "—"
    lines.append(f"| {c['a']} vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['std_diff_ddof1'])} | {ci} "
                 f"| {f(c['t'],'.3f')} | {f(c['p_raw'])} | {f(c['p_holm'])} | {f(c['sign_test_p'])} "
                 f"| {'是' if c.get('significant_holm_0.05') else ('否' if c.get('significant_holm_0.05') is False else '—')} |")
lines += ["", "## 传统参照（确定性单次，描述性）", "", "| 方法 | composite5 | 阈值P99 |", "|---|---|---|"]
for k, v in trad.items():
    lines.append(f"| {k} | {v['composite5']:.4f} | {v['threshold_p99']:.6f} |")
lines += ["", "> 统计量仅1715训练窗102900点float64总体std+1e-6；训练/验证/测试同一变换；推理单次重参数化采样。",
          "> 逐机组明细见各 per_seed/*.p1a_eval.json；发散种子保留FAILED日志。"]
open(f"{OUT}/summary/p1a_main_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved p1a_summary.json + p1a_main_table.md")
print(json.dumps({"F": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm','sign_test_p')} for c in F]}, indent=1))
print("STATS_DONE")
