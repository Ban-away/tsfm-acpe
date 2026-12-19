# -*- coding: utf-8 -*-
"""P1-B 统计（探索性P1B-F）：full(global×ID,P1-A) vs internal-IN(global×IN)。
composite5 + 晚段AUC，配对t+精确符号+95%CI。npz只读。"""
import json, os
import numpy as np
from scipy import stats
ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
P1A = f"{ROOT}/P1A_strict"; OUT = f"{ROOT}/P1B_entry"
SEEDS = [42, 123, 456, 789, 2024]

def comp(j):
    c = j.get("composite5")
    return c if c is not None else (j.get("p1a_eval") or {}).get("composite5")

def load(base, tag):
    p = f"{base}/per_seed/{tag}.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if j.get("converged") and comp(j) is not None:
            return j
    if os.path.exists(f"{base}/per_seed/{tag}.FAILED.json"):
        return {"diverged": True}
    return None

idm = {s: load(P1A, f"p1a_full_s{s}") for s in SEEDS}
inm = {s: load(OUT, f"p1b_in_s{s}") for s in SEEDS}
missing = [f"in_s{s}" for s in SEEDS if inm[s] is None]
if missing:
    raise SystemExit(f"MISSING {missing}")

def paired(metric_fn, name):
    seeds = [s for s in SEEDS if not idm[s].get("diverged") and not inm[s].get("diverged")]
    x = np.array([metric_fn(idm[s]) for s in seeds]); y = np.array([metric_fn(inm[s]) for s in seeds])
    d = x - y; n = len(seeds)
    rec = {"metric": name, "n": n, "seeds": seeds,
           "ID_mean": float(x.mean()), "IN_mean": float(y.mean()),
           "mean_diff_ID_minus_IN": float(d.mean()),
           "per_seed_diff": {str(s): float(v) for s, v in zip(seeds, d)}}
    if n >= 2:
        t, p = stats.ttest_rel(x, y); se = d.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
        rec.update({"std_diff": float(d.std(ddof=1)), "t": float(t), "p_raw": float(p),
                    "ci95": [float(d.mean() - tc * se), float(d.mean() + tc * se)],
                    "sign_test_p": float(stats.binomtest(int((d > 0).sum()), n, 0.5).pvalue)})
    return rec

summary = {"experiment": "P1B_entry", "comparison": "global×ID(P1-A full) vs global×IN(internal-in)",
           "family": "P1B-F exploratory", "single_factor": "encoder internal InstanceNorm keep vs remove",
           "tests": [paired(lambda j: comp(j), "composite5"),
                     paired(lambda j: j["p1a_eval"]["auc_late"], "auc_late")],
           "IN_per_seed": {str(s): {"composite5": comp(inm[s]), "auc_late": inm[s]["p1a_eval"]["auc_late"]}
                           for s in SEEDS if not inm[s].get("diverged")},
           "IN_diverged": [s for s in SEEDS if inm[s].get("diverged")],
           "note": "探索性小样本；入口独立贡献限于固定外部全局标准化后内部IN vs ID；历史旧标签IN0.8627/ID0.9831仅作背景。"}
os.makedirs(f"{OUT}/summary", exist_ok=True)
json.dump(summary, open(f"{OUT}/summary/p1b_summary.json", "w"), ensure_ascii=False, indent=1)
lines = ["# P1-B 入口归一化对照（探索性，composite5@自身验证P99，v2核定）", "",
         "| 比较 | n | ID均值 | IN均值 | 均值差(ID−IN) | 差std | 95%CI | t | p | 符号p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
for c in summary["tests"]:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    ci = f"[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]" if c.get("ci95") else "—"
    lines.append(f"| {c['metric']} | {c['n']} | {f(c['ID_mean'])} | {f(c['IN_mean'])} | {f(c['mean_diff_ID_minus_IN'],'+.4f')} "
                 f"| {f(c.get('std_diff'))} | {ci} | {f(c.get('t'),'.3f')} | {f(c.get('p_raw'))} | {f(c.get('sign_test_p'))} |")
lines += ["", "> 单因素：仅内部InstanceNorm保留vs移除，外部全局标准化/解码目标/误差空间/超参全一致。",
          "> 探索性小样本，不并入P1A-F主族；入口独立贡献限于固定外部标准化后内部IN vs ID。"]
open(f"{OUT}/summary/p1b_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved p1b_summary.json + p1b_table.md")
print(json.dumps(summary["tests"], indent=1, ensure_ascii=False))
print("STATS_DONE")
