# -*- coding: utf-8 -*-
"""t5: G4 四位置汇总 + F4/F4aux Holm + 参数量/开销表 + cc混杂参考。
latent=E3 D_film（G1已npz核对）。主指标 paper5_full@max_P99。"""
import json, os
import numpy as np
from scipy import stats

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G4_mod_position"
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

e3 = json.load(open(f"{ROOT}/G1_film_branch/summary/e3_reuse_verification.json"))
arms = {"latent": {}, "concat": {}, "repr": {}, "resid": {}}
runs_meta = {}; failures = {}
for i, s in enumerate(SEEDS):
    d = e3["D_film"][i]
    assert d["seed"] == s
    arms["latent"][s] = {k: d[k2] for k, k2 in
                         [("paper5_full", "paper5_full_recomputed"), ("auc_late", "auc_late"),
                          ("auc_full", "auc_full"), ("pr_auc_full", "pr_auc_full_recomputed"),
                          ("f1", "f1"), ("prec", "prec"), ("rec", "rec"), ("fpr", "fpr")]}
    arms["latent"][s]["source"] = "e3_D_film(npz复算)"
    for arm in ("concat", "repr", "resid"):
        ps, st = load_ps(f"g4_{arm}_s{s}")
        if st == "ok":
            m = ps["primary_metrics"]
            arms[arm][s] = {k: m.get(k) for k in METRICS}; arms[arm][s]["source"] = "new_run"
            runs_meta[f"g4_{arm}_s{s}"] = ps
        elif st == "failed":
            arms[arm][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch"), "source": "new_run_diverged"}
            failures[f"g4_{arm}_s{s}"] = ps
        else:
            raise SystemExit(f"MISSING g4_{arm}_s{s} — 队列未完成，拒绝出统计")

diverged_count = {a: sum(1 for s in SEEDS if arms[a][s].get("diverged")) for a in arms}
descriptive_only = {a: diverged_count[a] >= 2 for a in arms}

checks = []
for tag, ps in runs_meta.items():
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ok = (ps["converged"] and len(z["scores"]) == 33692
          and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
          and cfg["head_clip"] is False and cfg["input_norm"] == "global"
          and os.path.getsize(f"{OUT}/logs/{tag}.log") > 0
          and os.path.exists(ps["checkpoint_path"]))
    checks.append({"tag": tag, "ok": bool(ok), "mod_position": cfg["mod_position"],
                   "head_params": ps["head_param_count"], "extra_params": ps["extra_param_count"],
                   "film_params": ps["film_param_count"],
                   "train_seconds": ps["train_seconds"], "eval_seconds": ps.get("eval_seconds"),
                   "thr_p99": ps["threshold_p99_value"], "commit": cfg["commit"],
                   "film_response": ps["film_response_val"]})

# cc 参考臂（head-concat + head_clip=true，混杂，不入检验族）
cc_ref = {}
for s in SEEDS:
    p = f"/root/autodl-tmp/code/runs/full_validation/p0_unified_cc_DS02_s{s}.json"
    if os.path.exists(p):
        d = json.load(open(p))
        r = d.get("finetune_c0", {})
        m = r.get("all_score_results", {}).get("max_P99", {})
        cc_ref[s] = {"paper5_full": m.get("paper5_full"), "auc_late": m.get("auc_late"),
                     "head_clip": r.get("config", {}).get("head_clip")}

def arm_stats(arm):
    out = {}
    avail = [s for s in SEEDS if not arms[arm][s].get("diverged")]
    for k in METRICS:
        v = np.array([arms[arm][s][k] for s in avail], dtype=float)
        out[k] = {"per_seed": {str(s): (float(arms[arm][s][k]) if not arms[arm][s].get("diverged") else "DIV") for s in SEEDS},
                  "n_available": len(avail),
                  "mean": float(v.mean()) if len(v) else None,
                  "std_sample_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                  "std_pop_ddof0": float(v.std(ddof=0)) if len(v) else None}
    return out

summary = {"experiment": "G4_mod_position", "primary_metric": "paper5_full@max_P99",
           "seeds": SEEDS, "arms": {a: arm_stats(a) for a in arms},
           "diverged_count": diverged_count, "descriptive_only_arms": descriptive_only,
           "failures": {k: {"diverged_epoch": v.get("diverged_epoch")} for k, v in failures.items()},
           "completeness": checks,
           "cc_reference_headconcat_headclip_true": cc_ref,
           "note": "cc臂为head-concat+head_clip=true历史口径，仅作附加参考不入F4；等容量对照未做→结论限定当前实现；各臂工况覆盖相同(窗均值4维,全局标准化,无未来信息)。",
           "divergence_rule": "预注册：发散种子listwise剔除并显式报告n；臂发散≥2种子降级描述性。"}

def paired(a, b):
    seeds = [s for s in SEEDS if not arms[a][s].get("diverged") and not arms[b][s].get("diverged")]
    x = np.array([arms[a][s]["paper5_full"] for s in seeds]); y = np.array([arms[b][s]["paper5_full"] for s in seeds])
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
        rec.update({"t": None, "df": None, "p_raw": None})
    return rec

F4 = [paired("latent", "concat"), paired("latent", "repr"), paired("latent", "resid")]
testable = [c for c in F4 if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F4:
    c["family"] = "F4"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
F4aux = [paired("concat", "repr"), paired("concat", "resid"), paired("repr", "resid")]
testable = [c for c in F4aux if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F4aux:
    c["family"] = "F4aux"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
summary["tests"] = {"F4": F4, "F4aux": F4aux}
json.dump(summary, open(f"{OUT}/summary/g4_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G4 调制位置对照 —— 四位置汇总（paper5_full@max_P99）", "",
         "> latent 复用 E3 D_film（G1 已 npz 核对）。等容量对照未做，结论限定当前实现。",
         f"> 发散记录：{json.dumps(summary['failures'], ensure_ascii=False)}；降级描述性臂：{[a for a,v in descriptive_only.items() if v]}", "",
         "| 位置 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(SEEDS) + 1)]
for a in ("latent", "concat", "repr", "resid"):
    st = summary["arms"][a]["paper5_full"]
    row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
    ms = f"{st['mean']:.4f}±{st['std_sample_ddof1']:.4f} (n={st['n_available']})" if st['mean'] is not None else "NA"
    lines.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
lines += ["", "## F4 主族 / F4aux 辅助族（Holm3，listwise）", "",
          "| 族 | 比较 | n | 均值差 | 差std | t | p原始 | p_Holm | 显著 | a>b |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for c in F4 + F4aux:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    lines.append(f"| {c['family']} | {c['a']} vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['std_diff_ddof1'])} "
                 f"| {f(c['t'],'.3f')} | {f(c['p_raw'])} | {f(c['p_holm'])} "
                 f"| {'是' if c['significant_holm_0.05'] else ('否' if c['significant_holm_0.05'] is False else '—')} "
                 f"| {c['direction_a_gt_b']}/{c['n']} |")
lines += ["", "## 参数量与开销（新run）", "",
          "| run | 位置 | head参数 | 位置模块参数 | film参数 | 训练(s) | 评测推理(s) |",
          "|---|---|---|---|---|---|---|"]
for c in checks:
    lines.append(f"| {c['tag']} | {c['mod_position']} | {c['head_params']} | {c['extra_params']} | {c['film_params']} "
                 f"| {c['train_seconds']:.0f} | {c['eval_seconds']:.1f} |")
lines += ["", "## cc 参考臂（head-concat + head_clip=true，混杂，不入检验族）", "",
          "| seed | paper5_full | auc_late | head_clip |", "|---|---|---|---|"]
for s, r in cc_ref.items():
    lines.append(f"| {s} | {r['paper5_full']:.4f} | {r['auc_late']:.4f} | {r['head_clip']} |")
lines += ["", "> input-concat 接口适配：Chronos-2 通道无关，14→18 通道（工况4维窗内恒定广播），重构目标仍14传感通道；",
          "> output-residual 作用于标准化输出空间（非反标准化量测）；各臂工况覆盖相同、无未来信息。"]
open(f"{OUT}/summary/g4_position_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g4_summary.json + g4_position_table.md")
print(json.dumps({"diverged_count": diverged_count,
                  "F4": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm')} for c in F4],
                  "F4aux": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm')} for c in F4aux]},
                 ensure_ascii=False, indent=1))
print("STATS_DONE")
