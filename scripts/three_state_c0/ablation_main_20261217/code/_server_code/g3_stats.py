# -*- coding: utf-8 -*-
"""t4: G3 2×2 对照 + F3(auc_late@max, Holm3) + F3b(paper5_full, 单检验) + 信息保留分析。
main=E3 D_film（G1已npz核对）；restoreIN=v3归档（t1核验，仅晚段AUC可用）；perwin=新run。"""
import json, os
import numpy as np
from scipy import stats

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G3_norm_identity"
SEEDS = [42, 123, 456, 789, 2024]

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

e3 = json.load(open(f"{ROOT}/G1_film_branch/summary/e3_reuse_verification.json"))
rin = json.load(open(f"{OUT}/summary/restoreIN_archive_verification.json"))
arms = {"main": {}, "restoreIN": {}, "perwin": {}}
runs_meta = {}; failures = {}
for i, s in enumerate(SEEDS):
    d = e3["D_film"][i]; r = rin["per_seed"][i]
    assert d["seed"] == s and r["seed"] == s
    arms["main"][s] = {"auc_late": d["auc_late"], "paper5_full": d["paper5_full_recomputed"],
                       "auc_full": d["auc_full"], "pr_auc_full": d["pr_auc_full_recomputed"],
                       "f1": d["f1"], "prec": d["prec"], "rec": d["rec"], "fpr": d["fpr"],
                       "source": "e3_D_film(npz复算)"}
    arms["restoreIN"][s] = {"auc_late": r["auc_late_max"], "source": "v3归档(仅晚段AUC,缺PR-AUC无npz)"}
    ps, st = load_ps(f"g3_perwin_s{s}")
    if st == "ok":
        m = ps["primary_metrics"]
        arms["perwin"][s] = {k: m.get(k) for k in ("auc_late", "paper5_full", "auc_full", "pr_auc_full", "f1", "prec", "rec", "fpr")}
        arms["perwin"][s]["source"] = "new_run"
        runs_meta[f"g3_perwin_s{s}"] = ps
    elif st == "failed":
        arms["perwin"][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch"), "source": "new_run_diverged"}
        failures[f"g3_perwin_s{s}"] = ps
    else:
        raise SystemExit(f"MISSING g3_perwin_s{s} — 队列未完成，拒绝出统计")

diverged_count = {a: sum(1 for s in SEEDS if arms[a][s].get("diverged")) for a in arms}
descriptive_only = {a: diverged_count[a] >= 2 for a in arms}

checks = []
for tag, ps in runs_meta.items():
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ok = (ps["converged"] and len(z["scores"]) == 33692
          and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
          and cfg["input_norm"] == "perwindow" and cfg["head_clip"] is False
          and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0
          and os.path.exists(ps["checkpoint_path"]))
    checks.append({"tag": tag, "ok": bool(ok), "thr_p99": ps["threshold_p99_value"],
                   "train_seconds": ps["train_seconds"], "commit": cfg["commit"],
                   "input_norm": cfg["input_norm"], "norm_note": cfg.get("norm_note")})

def arm_stats(arm, keys):
    out = {}
    avail = [s for s in SEEDS if not arms[arm][s].get("diverged")]
    for k in keys:
        v = np.array([arms[arm][s][k] for s in avail], dtype=float)
        out[k] = {"per_seed": {str(s): (float(arms[arm][s][k]) if not arms[arm][s].get("diverged") else "DIV") for s in SEEDS},
                  "n_available": len(avail),
                  "mean": float(v.mean()) if len(v) else None,
                  "std_sample_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                  "std_pop_ddof0": float(v.std(ddof=0)) if len(v) else None}
    return out

summary = {"experiment": "G3_norm_identity",
           "primary_metric_F3": "auc_late@max(阈值无关)", "secondary_F3b": "paper5_full@max_P99",
           "seeds": SEEDS,
           "arms": {"main": arm_stats("main", ["auc_late", "paper5_full", "auc_full", "pr_auc_full", "f1", "prec", "rec", "fpr"]),
                    "restoreIN": arm_stats("restoreIN", ["auc_late"]),
                    "perwin": arm_stats("perwin", ["auc_late", "paper5_full", "auc_full", "pr_auc_full", "f1", "prec", "rec", "fpr"])},
           "diverged_count": diverged_count, "descriptive_only_arms": descriptive_only,
           "failures": {k: {"diverged_epoch": v.get("diverged_epoch")} for k, v in failures.items()},
           "completeness": checks,
           "note": "restoreIN缺PR-AUC无npz→F3主比较仅晚段AUC（任务书§5.2）；逐窗统计不恢复，评分在逐窗标准化空间；工况向量仍全局标准化。",
           "table_2x2": {"global+ID": "main(复用)", "global+IN": "restoreIN(复用,仅auc_late)",
                          "perwindow+ID": "perwin(新run)", "perwindow+IN": "原生路径(可选,未运行,已有证据足够)"}}

def paired(a, b, metric):
    seeds = [s for s in SEEDS if not arms[a][s].get("diverged") and not arms[b][s].get("diverged")
             and metric in arms[a][s] and metric in arms[b][s]]
    x = np.array([arms[a][s][metric] for s in seeds]); y = np.array([arms[b][s][metric] for s in seeds])
    diff = x - y
    rec = {"a": a, "b": b, "metric": metric, "n": len(seeds), "seeds_used": seeds,
           "per_seed_diff": {str(s): float(d) for s, d in zip(seeds, diff)},
           "mean_diff": float(diff.mean()) if len(diff) else None,
           "std_diff_ddof1": float(diff.std(ddof=1)) if len(diff) > 1 else None,
           "direction_a_gt_b": int((diff > 0).sum()),
           "descriptive_only": bool(descriptive_only[a] or descriptive_only[b] or len(seeds) < 3)}
    if len(seeds) >= 3:
        t, p = stats.ttest_rel(x, y)
        rec.update({"t": float(t), "df": len(seeds) - 1, "p_raw": float(p)})
    else:
        rec.update({"t": None, "df": None, "p_raw": None})
    return rec

F3 = [paired("main", "restoreIN", "auc_late"), paired("main", "perwin", "auc_late"),
      paired("restoreIN", "perwin", "auc_late")]
testable = [c for c in F3 if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F3:
    c["family"] = "F3"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
F3b = [paired("main", "perwin", "paper5_full")]
for c in F3b:
    c["family"] = "F3b_single_test"
    if c["p_raw"] is not None and not c["descriptive_only"]:
        c["p_holm"] = c["p_raw"]; c["significant_holm_0.05"] = c["p_raw"] < 0.05
summary["tests"] = {"F3": F3, "F3b": F3b}
json.dump(summary, open(f"{OUT}/summary/g3_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G3 输入标准化×内部归一化 2×2 对照", "",
         "> F3 主指标 auc_late@max（restoreIN 缺 PR-AUC，任务书§5.2）；F3b 补充 paper5_full@max_P99（仅 main/perwin）。",
         f"> 发散记录：{json.dumps(summary['failures'], ensure_ascii=False)}", "",
         "| 输入侧 \\ 编码器内部 | IdentityNorm | InstanceNorm |",
         "|---|---|---|",
         f"| 全局标准化 | main（复用E3） | restoreIN（复用v3，仅auc_late） |",
         f"| 逐窗标准化 | perwin（新run） | 原生路径（可选，未运行） |", "",
         "## 晚段 AUC（max，逐种子）", "",
         "| 臂 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1) |",
         "|---|" + "---|" * (len(SEEDS) + 1)]
for a in ("main", "restoreIN", "perwin"):
    st = summary["arms"][a]["auc_late"]
    row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
    ms = f"{st['mean']:.4f}±{st['std_sample_ddof1']:.4f} (n={st['n_available']})" if st['mean'] is not None else "NA"
    lines.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
lines += ["", "## F3 配对检验（auc_late，Holm3）", "",
          "| 比较 | n | 均值差 | 差std | t | p原始 | p_Holm | 显著 | a>b |",
          "|---|---|---|---|---|---|---|---|---|"]
for c in F3:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    lines.append(f"| {c['a']} vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['std_diff_ddof1'])} "
                 f"| {f(c['t'],'.3f')} | {f(c['p_raw'])} | {f(c['p_holm'])} "
                 f"| {'是' if c['significant_holm_0.05'] else ('否' if c['significant_holm_0.05'] is False else '—')} "
                 f"| {c['direction_a_gt_b']}/{c['n']} |")
lines += ["", "## F3b 补充（paper5_full@max_P99，单检验）", ""]
for c in F3b:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    lines.append(f"- main vs perwin：n={c['n']} Δ={f(c['mean_diff'],'+.4f')} p={f(c['p_raw'])} "
                 f"{'显著' if c.get('significant_holm_0.05') else '不显著'}")
lines += ["", "## 工作点指标（perwin 新run，P99 固定阈值）", "",
          "| run | thr_P99 | f1 | prec | fpr | auc_full | pr_auc_full |", "|---|---|---|---|---|---|---|"]
for c in checks:
    ps = runs_meta[c["tag"]]; m = ps["primary_metrics"]
    lines.append(f"| {c['tag']} | {c['thr_p99']:.6f} | {m['f1']:.4f} | {m['prec']:.4f} | {m['fpr']:.4f} "
                 f"| {m['auc_full']:.4f} | {m['pr_auc_full']:.4f} |")
lines += ["", "## 信息保留机制说明", "",
          "- 逐窗标准化在输入侧移除每窗均值/尺度（不恢复），评分在逐窗标准化空间；与编码器内部 InstanceNorm 的区别：作用位置（输入 vs 内部表征）与是否可逆。",
          "- 全局标准化保留跨窗绝对尺度信息；restoreIN 在内部移除逐窗统计。",
          "- 判读约束：若仅 main≫restoreIN 而 main≈perwin，只能证内部恒等必要，不声称全局标准化独立必要。"]
open(f"{OUT}/summary/g3_2x2_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g3_summary.json + g3_2x2_table.md")
print(json.dumps({"F3": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm')} for c in F3],
                  "F3b": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw')} for c in F3b]}, indent=1))
print("STATS_DONE")
