# -*- coding: utf-8 -*-
"""t3: G2 三臂汇总 + F2 Holm + 后验收缩分析（预注册 PROTOCOL.md，发散感知）。
full VAE 复用 E3 D_film（G1 已 npz 复算核对）。主指标 paper5_full@max_P99。"""
import json, os
import numpy as np
from scipy import stats

ROOT = "/root/autodl-tmp/code/runs/ablation_main_20261217"
OUT = f"{ROOT}/G2_strict_vae"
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
arms = {"full": {}, "det": {}, "sampnokl": {}}
runs_meta = {}; failures = {}
for i, s in enumerate(SEEDS):
    d = e3["D_film"][i]
    assert d["seed"] == s
    arms["full"][s] = {"paper5_full": d["paper5_full_recomputed"], "auc_late": d["auc_late"],
                       "auc_full": d["auc_full"], "pr_auc_full": d["pr_auc_full_recomputed"],
                       "f1": d["f1"], "prec": d["prec"], "rec": d["rec"], "fpr": d["fpr"],
                       "source": "e3_D_film(npz复算,G1已核对)"}
    for arm in ("det", "sampnokl"):
        ps, st = load_ps(f"g2_{arm}_s{s}")
        if st == "ok":
            m = ps["primary_metrics"]
            arms[arm][s] = {k: m.get(k) for k in METRICS}; arms[arm][s]["source"] = "new_run"
            runs_meta[f"g2_{arm}_s{s}"] = ps
        elif st == "failed":
            arms[arm][s] = {"diverged": True, "diverged_epoch": ps.get("diverged_epoch"),
                            "final_loss": str(ps.get("final_loss")), "source": "new_run_diverged"}
            failures[f"g2_{arm}_s{s}"] = ps
        else:
            raise SystemExit(f"MISSING g2_{arm}_s{s} — 队列未完成，拒绝出统计")

diverged_count = {a: sum(1 for s in SEEDS if arms[a][s].get("diverged")) for a in arms}
descriptive_only = {a: diverged_count[a] >= 2 for a in arms}

checks = []
for tag, ps in runs_meta.items():
    cfg = json.load(open(ps["config_path"]))
    z = np.load(ps["raw_score_path"])
    ckptp = ps.get("checkpoint_path"); logp = f"{OUT}/logs/{tag}.log"
    ok = (os.path.exists(logp) and os.path.getsize(logp) > 0
          and (ckptp is None or os.path.exists(ckptp))
          and ps["converged"] and len(z["scores"]) == 33692
          and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
          and cfg["head_clip"] is False and cfg["KL_WEIGHT"] == 0.0
          and set(z.files) >= {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"})
    checks.append({"tag": tag, "ok": bool(ok), "thr_p99": ps["threshold_p99_value"],
                   "train_seconds": ps["train_seconds"], "commit": cfg["commit"],
                   "vae_mode": cfg["vae_mode"], "kl_weight": cfg["KL_WEIGHT"],
                   "posterior": ps["posterior_val"],
                   "kl_curve_last10_mean": float(np.mean(ps["kl_curve"][-10:]))})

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

summary = {"experiment": "G2_strict_vae", "primary_metric": "paper5_full@max_P99",
           "seeds": SEEDS, "arms": {a: arm_stats(a) for a in arms},
           "diverged_count": diverged_count, "descriptive_only_arms": descriptive_only,
           "failures": {k: {"diverged_epoch": v.get("diverged_epoch"), "final_loss": str(v.get("final_loss"))}
                        for k, v in failures.items()},
           "completeness": checks,
           "note": "严格臂KL权重=0且不连入损失图；head_clip=false对齐主配置；旧noVAE(lv=0→KL=0.5mu²,head_clip=true)不入主表。",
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

F2 = [paired("full", "det"), paired("full", "sampnokl"), paired("det", "sampnokl")]
testable = [c for c in F2 if c["p_raw"] is not None and not c["descriptive_only"]]
for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
    c["p_holm"] = adj; c["significant_holm_0.05"] = adj < 0.05
for c in F2:
    c["family"] = "F2"; c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
summary["tests"] = {"F2": F2}

# 后验收缩分析（任务书§4.3：保留后验参数，分析过强/过弱正则与后验收缩）
post_rows = []
for c in checks:
    p = c["posterior"]
    post_rows.append({"tag": c["tag"], "vae_mode": c["vae_mode"],
                      "mu_mean": p["mu_mean"], "mu_std": p["mu_std"],
                      "logvar_mean": p["logvar_mean"], "logvar_std": p["logvar_std"],
                      "post_sigma_mean": p["post_sigma_mean"], "kl_final_val": p["kl_final_val"],
                      "kl_curve_last10_mean": c["kl_curve_last10_mean"]})
summary["posterior_analysis"] = post_rows
json.dump(summary, open(f"{OUT}/summary/g2_summary.json", "w"), ensure_ascii=False, indent=1)

lines = ["# G2 严格变分消融 —— 三臂汇总（paper5_full@max_P99）", "",
         "> 生成自 g2_stats.py。full 复用 E3 D_film（G1 已 npz 复算核对）。严格臂 KL=0、head_clip=false。",
         f"> 发散记录：{json.dumps(summary['failures'], ensure_ascii=False)}；降级描述性臂：{[a for a,v in descriptive_only.items() if v]}", "",
         "| 臂 | " + " | ".join(str(s) for s in SEEDS) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(SEEDS) + 1)]
for a in ("full", "det", "sampnokl"):
    st = summary["arms"][a]["paper5_full"]
    row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in SEEDS]
    ms = f"{st['mean']:.4f}±{st['std_sample_ddof1']:.4f} (n={st['n_available']})" if st['mean'] is not None else "NA"
    lines.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
lines += ["", "## F2 配对检验（族内 Holm；listwise，显式n）", "",
          "| 比较 | n | 均值差 | 差std | t | p原始 | p_Holm | 显著 | a>b种子数 | 描述性 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for c in F2:
    f = lambda v, fmt=".4f": (format(v, fmt) if v is not None else "—")
    lines.append(f"| {c['a']} vs {c['b']} | {c['n']} | {f(c['mean_diff'],'+.4f')} | {f(c['std_diff_ddof1'])} "
                 f"| {f(c['t'],'.3f')} | {f(c['p_raw'])} | {f(c['p_holm'])} "
                 f"| {'是' if c['significant_holm_0.05'] else ('否' if c['significant_holm_0.05'] is False else '—')} "
                 f"| {c['direction_a_gt_b']}/{c['n']} | {'是' if c['descriptive_only'] else '否'} |")
lines += ["", "## 后验分布与收缩（验证集，训练后）", "",
          "| run | vae_mode | mu_mean | mu_std | logvar_mean | post_sigma_mean | KL_val(诊断,不入损失) |",
          "|---|---|---|---|---|---|---|"]
for r in post_rows:
    lines.append(f"| {r['tag']} | {r['vae_mode']} | {r['mu_mean']:.3f} | {r['mu_std']:.3f} "
                 f"| {r['logvar_mean']:.3f} | {r['post_sigma_mean']:.4f} | {r['kl_final_val']:.1f} |")
lines += ["", "> det 臂 to_logvar 无梯度（仅诊断）；sampnokl 的 lv 仅通过采样路径受梯度；full(E3) 的 KL 参与损失。",
          "> 旧 noVAE（lv=0→KL=0.5‖μ‖²、head_clip=true）为历史混杂口径，不入本表。"]
open(f"{OUT}/summary/g2_three_arm_table.md", "w", encoding="utf-8").write("\n".join(lines))
print("saved g2_summary.json + g2_three_arm_table.md")
print(json.dumps({"diverged_count": diverged_count,
                  "F2": [{k: c.get(k) for k in ('a','b','n','mean_diff','p_raw','p_holm','descriptive_only')} for c in F2]},
                 ensure_ascii=False, indent=1))
print("STATS_DONE")
