# -*- coding: utf-8 -*-
"""t2: G1 四臂汇总 + 配对差 + F1/F1aux Holm（预注册 PROTOCOL.md，发散感知版）。
服务器运行。输入: per_seed/*.json（含 *.FAILED.json）+ summary/e3_reuse_verification.json。
主指标 paper5_full@max_P99；noFiLM s456 用 BS64 补跑值（BS8 仅敏感性）。
发散规则（预注册）：发散种子如实记录；配对检验 listwise 用两臂共同可用种子并显式报告 n；
某臂发散≥2种子 → 该臂相关结论降级为描述性（descriptive_only 标记）。"""
import json, os
import numpy as np
from scipy import stats

OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch"
SEEDS = [42, 123, 456, 789, 2024]
METRICS = ["paper5_full", "auc_late", "auc_full", "pr_auc_full", "f1", "prec", "rec", "fpr"]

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

e3 = json.load(open(f"{OUT}/summary/e3_reuse_verification.json"))
arms = {"full": {}, "scale": {}, "shift": {}, "no": {}, "no_bs8_sensitivity": {}}
runs_meta = {}; failures = {}
for i, s in enumerate(SEEDS):
    d = e3["D_film"][i]; a = e3["A_none"][i]
    assert d["seed"] == s and a["seed"] == s
    arms["full"][s] = {"paper5_full": d["paper5_full_recomputed"], "auc_late": d["auc_late"],
                       "auc_full": d["auc_full"], "pr_auc_full": d["pr_auc_full_recomputed"],
                       "f1": d["f1"], "prec": d["prec"], "rec": d["rec"], "fpr": d["fpr"],
                       "source": "e3_D_film(npz复算)"}
    arms["no_bs8_sensitivity"][s] = {"paper5_full": a["paper5_full_recomputed"], "auc_late": a["auc_late"],
                                     "auc_full": a["auc_full"], "pr_auc_full": a["pr_auc_full_recomputed"],
                                     "f1": a["f1"], "prec": a["prec"], "rec": a["rec"], "fpr": a["fpr"],
                                     "source": "e3_A_none(BS8)" if s == 456 else "e3_A_none(npz复算)"}
    arms["no"][s] = dict(arms["no_bs8_sensitivity"][s])
    for arm in ("scale", "shift"):
        ps, st = load_ps(f"g1_{arm}_s{s}")
        if st == "ok":
            m = ps["primary_metrics"]
            arms[arm][s] = {k: m.get(k) for k in METRICS}; arms[arm][s]["source"] = "new_run"
            runs_meta[f"g1_{arm}_s{s}"] = ps
        elif st == "failed":
            arms[arm][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch"),
                            "final_loss": str(ps.get("final_loss")), "source": "new_run_diverged"}
            failures[f"g1_{arm}_s{s}"] = ps
        else:
            raise SystemExit(f"MISSING run g1_{arm}_s{s} — 队列未完成，拒绝出统计")
ps_no, st_no = load_ps("g1_no_s456")
if st_no == "ok":
    m = ps_no["primary_metrics"]
    arms["no"][456] = {k: m.get(k) for k in METRICS}; arms["no"][456]["source"] = "new_run_BS64(替换BS8)"
    runs_meta["g1_no_s456"] = ps_no
elif st_no == "failed":
    arms["no"][456] = {"diverged": True, "diverged_epoch": ps_no.get("diverged_epoch"),
                       "source": "new_run_BS64_diverged"}
    failures["g1_no_s456"] = ps_no
else:
    raise SystemExit("MISSING g1_no_s456 — 补跑未完成，拒绝出统计")

diverged_count = {a: sum(1 for s in SEEDS if arms[a][s].get("diverged")) for a in arms}
descriptive_only = {a: diverged_count[a] >= 2 for a in arms}

# ---------- 完整性检查 ----------
checks = []
for tag, ps in runs_meta.items():
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ckptp = ps.get("checkpoint_path"); logp = f"{OUT}/logs/{tag}.log"
    ok = (os.path.exists(logp) and os.path.getsize(logp) > 0
          and (ckptp is None or os.path.exists(ckptp))
          and ps["converged"] and len(z["scores"]) == 33692
          and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
          and set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"}
          and cfg["head_clip"] is False)
    checks.append({"tag": tag, "ok": bool(ok), "n_test": int(len(z["scores"])),
                   "train_windows": cfg["train_windows"], "val_windows": cfg["val_windows"],
                   "thr_p99": ps["threshold_p99_value"], "train_seconds": ps["train_seconds"],
                   "film_params": ps["film_param_count"], "head_params": ps["head_param_count"],
                   "commit": cfg["commit"], "film_response": ps["film_response_val"],
                   "posterior": ps["posterior_val"]})

def arm_stats(arm):
    out = {}
    avail = [s for s in SEEDS if not arms[arm][s].get("diverged")]
    for k in METRICS:
        v = np.array([arms[arm][s][k] for s in avail], dtype=float)
        out[k] = {"per_seed": {str(s): (float(arms[arm][s][k]) if not arms[arm][s].get("diverged") else "DIV")
                               for s in SEEDS},
                  "n_available": len(avail),
                  "mean": float(v.mean()) if len(v) else None,
                  "std_sample_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                  "std_pop_ddof0": float(v.std(ddof=0)) if len(v) else None}
    return out

summary = {"experiment": "G1_film_branch", "primary_metric": "paper5_full@max_P99",
           "seeds": SEEDS, "arms": {a: arm_stats(a) for a in arms},
           "diverged_count": diverged_count, "descriptive_only_arms": descriptive_only,
           "failures": {k: {"diverged_epoch": v.get("diverged_epoch"), "final_loss": str(v.get("final_loss"))}
                        for k, v in failures.items()},
           "completeness": checks,
           "note_no_s456": "原归档e3_A_none_seed456为BS8；经captain批准按主协议BS64补跑(g1_no_s456)替换入F1aux正式检验；BS8值仅作敏感性参考。",
           "divergence_rule": "预注册：发散种子listwise剔除并显式报告n；臂发散≥2种子降级描述性。"}

def paired(a, b):
    seeds = [s for s in SEEDS if not arms[a][s].get("diverged") and not arms[b][s].get("diverged")]
    x = np.array([arms[a][s]["paper5_full"] for s in seeds])
    y = np.array([arms[b][s]["paper5_full"] for s in seeds])
    diff = x - y
    rec = {"a": a, "b": b, "n": len(seeds), "seeds_used": seeds,
           "excluded_seeds": [s for s in SEEDS if s not in seeds],
           "per_seed_diff": {str(s): float(d) for s, d in zip(seeds, diff)},
           "mean_diff": float(diff.mean()) if len(diff) else None,
           "std_diff_ddof1": float(diff.std(ddof=1)) if len(diff) > 1 else None,
           "direction_a_gt_b": int((diff > 0).sum()),
           "descriptive_only": bool(descriptive_only[a] or descriptive_only[b] or len(seeds) < 3)}
    if len(seeds) >= 3:
        t, p = stats.ttest_rel(x, y)
        rec.update({"t": float(t), "df": len(seeds) - 1, "p_raw": float(p)})
    else:
        rec.update({"t": None, "df": None, "p_raw": None, "note": "n<3，仅描述"})
    return rec

F1 = [paired("full", "scale"), paired("full", "shift"), paired("scale", "shift")]
testable = [c for c in F1 if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F1:
    c["family"] = "F1"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
F1aux = [paired("no", "full"), paired("no", "scale"), paired("no", "shift")]
testable = [c for c in F1aux if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F1aux:
    c["family"] = "F1aux"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
F1aux_bs8 = [paired("no_bs8_sensitivity", "full"), paired("no_bs8_sensitivity", "scale"),
             paired("no_bs8_sensitivity", "shift")]
for c in F1aux_bs8:
    c["family"] = "F1aux_BS8_sensitivity_descriptive_only"
summary["tests"] = {"F1": F1, "F1aux": F1aux, "F1aux_BS8_sensitivity": F1aux_bs8}
json.dump(summary, open(f"{OUT}/summary/g1_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G1 FiLM 单支路消融 —— 四臂汇总（paper5_full@max_P99）", "",
         "> 生成自 g1_stats.py（新run per_seed + E3 npz复算）。noFiLM s456 为 BS64 补跑值（原BS8仅敏感性）。",
         f"> 发散记录：{json.dumps(summary['failures'], ensure_ascii=False)}；降级描述性臂：{[a for a,v in descriptive_only.items() if v]}", "",
         "| 臂 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(SEEDS) + 1)]
for a in ("full", "scale", "shift", "no"):
    st = summary["arms"][a]["paper5_full"]
    row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
    ms = f"{st['mean']:.4f}±{st['std_sample_ddof1']:.4f} (n={st['n_available']})" if st['mean'] is not None else "NA"
    lines.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
lines += ["", "## 配对检验（F1 主族 / F1aux 辅助族，族内 Holm；listwise，显式n）", "",
          "| 族 | 比较 | n | 均值差 | 差std | t | p原始 | p_Holm | 显著 | a>b种子数 | 描述性 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
for c in F1 + F1aux:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    lines.append(f"| {c['family']} | {c['a']} vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['std_diff_ddof1'])} "
                 f"| {f(c['t'],'.3f')} | {f(c['p_raw'])} | {f(c['p_holm'])} "
                 f"| {'是' if c['significant_holm_0.05'] else ('否' if c['significant_holm_0.05'] is False else '—')} "
                 f"| {c['direction_a_gt_b']}/{c['n']} | {'是' if c['descriptive_only'] else '否'} |")
lines += ["", "## 支路参数量与训练后响应（验证集工况）", "",
          "| run | film参数量 | head参数量 | 响应 | 训练耗时(s) |", "|---|---|---|---|---|"]
for c in checks:
    fr = ", ".join(f"{k}={v:.4f}" for k, v in c["film_response"].items())
    lines.append(f"| {c['tag']} | {c['film_params']} | {c['head_params']} | {fr} | {c['train_seconds']:.0f} |")
lines += ["", "## 敏感性（仅描述，不作正式结论）", "",
          "noFiLM 原归档 s456=BS8 时 F1aux 配对差见 g1_summary.json 的 F1aux_BS8_sensitivity 段。"]
open(f"{OUT}/summary/g1_four_arm_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g1_summary.json + g1_four_arm_table.md")
print(json.dumps({"diverged_count": diverged_count,
                  "F1": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm','descriptive_only')} for c in F1],
                  "F1aux": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm','descriptive_only')} for c in F1aux]},
                 ensure_ascii=False, indent=1))
print("STATS_DONE")
