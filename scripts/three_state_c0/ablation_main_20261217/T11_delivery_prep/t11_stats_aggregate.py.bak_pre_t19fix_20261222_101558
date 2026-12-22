# -*- coding: utf-8 -*-
"""t11 整合②：全量统计汇总（CPU）。
- 各组逐run记录（tag/seed/arm/指标/收敛状态），指标=p1a_eval.composite5（P1A协议）或primary_metrics.paper5_full（旧协议），逐组注明。
- 组×臂 mean/std(ddof1)/n + 共同有效种子；发散FAILED登记（epoch/loss）；完成率=收敛/configs。
- 已有正式summary的组引用其文件（不重算Holm族，族定义以各组预注册summary为准）；无summary的组由per_seed聚合描述性均值。
- T24八数据集三分析引用Codex包summary.json+verification（不重做）。
输出：T11_delivery_prep/full_integration/ 下 aggregate JSON/CSV。
"""
import os, json, csv, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MIRROR = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.abspath(os.path.join(MIRROR, ".."))
OUT = os.path.join(HERE, "full_integration")
os.makedirs(OUT, exist_ok=True)
SEEDS = [42, 123, 456, 789, 2024]

GROUPS = ["G1_film_branch", "G2_strict_vae", "G3_norm_identity", "G4_mod_position",
          "G5_cross_dataset", "G6_unseen_conditions", "P1A_strict", "P1B_entry", "P1C_event_online",
          "T16_matched", "T17_loo", "T18_pointwise", "T19_AGTF30", "T19_unit_holdout", "T20_MUSE",
          "T21_N1", "T21_noncross_round1", "T21_noncross_round2", "T21_noncross_round3_DS02",
          "T21_noncross_round4_N1", "T21_noncross_round5_DS01", "T21_noncross_round6_N1",
          "T21_noncross_round7_DS08c", "T19_multiseed",
          "T22_transfer", "T22_verify_rng", "T22_verify_rng2"]
SUMMARY_REF = {
    "G1_film_branch": "summary/g1_summary.json", "G2_strict_vae": "summary/g2_summary.json",
    "G3_norm_identity": "summary/g3_summary.json", "G4_mod_position": "summary/g4_summary.json",
    "G5_cross_dataset": "summary/g5_maxp99_reextract.json", "G6_unseen_conditions": "summary/g6_summary.json",
    "P1A_strict": "summary/p1a_summary.json", "P1B_entry": "summary/p1b_summary.json",
    "T16_matched": "summary/t16_summary.json", "T18_pointwise": "summary/t18_summary.json",
    "T19_AGTF30": "summary/t19_lastwindow_eval.json", "T19_unit_holdout": "summary/t19_channel_audit.json",
    "T20_MUSE": "summary/t20_summary.json", "T22_transfer": "summary/t22_summary.json",
}

def run_metric(j):
    pe = j.get("p1a_eval")
    if isinstance(pe, dict) and pe.get("composite5") is not None:
        return pe["composite5"], "composite5(P1A协议)"
    pm = j.get("primary_metrics") or {}
    if pm.get("paper5_full") is not None:
        return pm["paper5_full"], "paper5_full(原协议)"
    if j.get("composite5") is not None:
        return j["composite5"], "composite5(P1A协议)"
    pr = j.get("primary") or {}
    if pr.get("paper5_full_late") is not None:
        return pr["paper5_full_late"], "paper5_full_late(G5固定P99)"
    fz = j.get("frozen") or {}
    if fz.get("composite5") is not None:
        return fz["composite5"], "composite5(T22冻结迁移)"
    return None, None

def seed_of(tag):
    import re
    m = re.search(r"_s(\d+)$", tag)
    return int(m.group(1)) if m else None

def arm_of(tag):
    t = tag.lower()
    if t.startswith("p1b_in"): return "IN"
    for m in ("mad", "pca", "knn", "lof", "ols"):
        if t == "p1a_" + m: return m
    for a in ("cnnae", "nofilm", "no_film", "_no_", "_full_", "scale", "shift", "repr", "concat", "resid",
              "det", "sampnokl", "perwin", "main", "latent"):
        if a in t:
            return {"no_film": "no", "nofilm": "no", "_no_": "no", "_full_": "full"}.get(a, a.strip("_"))
    return "other"

def sub_of(tag):
    """数据集/留出机组/变体维度（用于组内细分聚合）。"""
    import re
    m = re.match(r"nc_(DS\w+?)_(full|no|cnnae)_s\d+", tag)
    if m: return m.group(1)
    m = re.match(r"t17_loo_leave(\d+)_full_s\d+", tag)
    if m: return "leave" + m.group(1)
    m = re.match(r"t19_([A-Za-z]+)_(full|no)_s\d+", tag)
    if m: return m.group(1)
    m = re.match(r"t22_s\d+_(DS\w+)", tag)
    if m: return m.group(1)
    m = re.match(r"(g6_(?:interp|extrap))_", tag)
    if m: return m.group(1)
    m = re.match(r"t1[68]_(interp|extrap)_", tag)
    if m: return m.group(1)
    return None

agg = {"generated": "t11整合②统计汇总", "groups": {}, "failed_registry": [], "notes": []}
runs_csv = []
for g in GROUPS:
    gd = os.path.join(MIRROR, g)
    if not os.path.isdir(gd):
        agg["notes"].append(g + " 本地目录缺失"); continue
    psdir = os.path.join(gd, "per_seed")
    cfgdir = os.path.join(gd, "configs")
    n_cfg = len([f for f in os.listdir(cfgdir) if f.endswith(".json")]) if os.path.isdir(cfgdir) else 0
    runs, failed = [], []
    if os.path.isdir(psdir):
        for f in sorted(os.listdir(psdir)):
            p = os.path.join(psdir, f)
            if f.endswith(".FAILED.json"):
                if os.path.getsize(p) == 0: continue
                j = json.load(open(p, encoding="utf-8"))
                tag = f[:-len(".FAILED.json")]
                failed.append({"tag": tag, "seed": j.get("seed", seed_of(tag)),
                               "diverged_epoch": j.get("diverged_epoch"), "final_loss": str(j.get("final_loss")),
                               "status": j.get("status")})
                agg["failed_registry"].append({"group": g, **failed[-1]})
                runs_csv.append({"group": g, "tag": tag, "seed": j.get("seed", seed_of(tag)), "arm": arm_of(tag),
                                 "metric": "", "value": "", "status": "FAILED",
                                 "diverged_epoch": j.get("diverged_epoch")})
            elif f.endswith(".json") and ".p1a_eval" not in f and ".outer_exit" not in f:
                j = json.load(open(p, encoding="utf-8"))
                tag = f[:-len(".json")]
                v, mname = run_metric(j)
                conv = j.get("converged", True)
                runs.append({"tag": tag, "seed": j.get("seed", seed_of(tag)), "arm": arm_of(tag),
                             "value": v, "metric": mname, "converged": bool(conv)})
                runs_csv.append({"group": g, "tag": tag, "seed": j.get("seed", seed_of(tag)), "arm": arm_of(tag),
                                 "metric": mname or "", "value": v if v is not None else "",
                                 "status": "ok" if conv else "not_converged", "diverged_epoch": ""})
    # 组×臂聚合
    arms = {}
    for r in runs:
        if r["value"] is None or not r["converged"]: continue
        arms.setdefault(r["arm"], []).append(r)
    arm_stats = {}
    for a, rs in sorted(arms.items()):
        v = np.array([r["value"] for r in rs], float)
        arm_stats[a] = {"n": len(rs), "seeds": sorted(set(r["seed"] for r in rs if r["seed"] is not None)),
                        "mean": float(v.mean()), "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                        "metric": rs[0]["metric"]}
    # 组内细分（数据集/留出机组/变体 × 臂）
    subs = {}
    for r in runs:
        if r["value"] is None or not r["converged"]: continue
        s = sub_of(r["tag"])
        if s: subs.setdefault((s, r["arm"]), []).append(r["value"])
    sub_stats = {}
    for (s, a), vv in sorted(subs.items()):
        v = np.array(vv, float)
        sub_stats.setdefault(s, {})[a] = {"n": len(vv), "mean": float(v.mean()),
                                          "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None}
    # T17 supplement
    supp = {}
    sp = os.path.join(gd, "supplement_eval")
    if os.path.isdir(sp):
        for f in sorted(os.listdir(sp)):
            if f.endswith("_supp.json"):
                supp[f] = json.load(open(os.path.join(sp, f), encoding="utf-8"))
    entry = {"n_configs": n_cfg, "n_converged_runs": sum(1 for r in runs if r["converged"] and r["value"] is not None),
             "n_failed": len(failed), "failed": failed,
             "completion_rate": (sum(1 for r in runs if r["converged"] and r["value"] is not None) / n_cfg) if n_cfg else None,
             "arm_stats_descriptive": arm_stats,
             "sub_stats_descriptive": sub_stats if sub_stats else None,
             "official_summary_ref": SUMMARY_REF.get(g),
             "supplement_eval": supp if supp else None}
    # Codex10:2x修正：分母=计划数(configs+FAILED)，非仅成功配置；终态=收敛+失败
    n_conv = entry["n_converged_runs"]
    planned = n_cfg + len(failed)
    entry["planned"] = planned
    entry["terminal"] = n_conv + len(failed)
    entry["completion_rate_planned"] = (n_conv / planned) if planned else None
    entry["denominator_note"] = "completion_rate_planned=收敛/计划(configs+FAILED)；旧completion_rate分母仅configs，T19ms等含FAILED组以planned为准"
    entry["arm_stats_note"] = "臂均值为描述性（各自分母n），full与no分母不同时不可直接比较均值差；非配对检验；正式配对Holm族待Codex定义"
    # T19_multiseed 同种子 full-no 配对差（描述性，18对）
    if g == "T19_multiseed":
        import re
        by = {}
        for r in runs:
            if not r["converged"] or r["value"] is None: continue
            mm = re.match(r"t19_([A-Za-z]+)_(full|no)_s(\d+)", r["tag"])
            if mm: by[(mm.group(1), int(mm.group(3)), mm.group(2))] = r["value"]
        pairs = []
        for (v, s, a) in sorted(by):
            if a == "full" and (v, s, "no") in by:
                pairs.append({"variant": v, "seed": s, "full": by[(v, s, "full")], "no": by[(v, s, "no")],
                              "diff_full_minus_no": by[(v, s, "full")] - by[(v, s, "no")]})
        dv = np.array([p["diff_full_minus_no"] for p in pairs], float)
        entry["paired_full_no_same_seed_descriptive"] = {
            "n_pairs": len(pairs), "per_pair": pairs,
            "mean_diff": float(dv.mean()) if len(dv) else None,
            "std_diff_ddof1": float(dv.std(ddof=1)) if len(dv) > 1 else None,
            "note": "同种子有效配对18对（full臂18成功+2FAILED，no臂20全成功）；描述性差值非配对检验；正式Holm族待Codex定义不擅自"}
    agg["groups"][g] = entry

# T24 包引用
t24dir = os.path.join(RES, "P1离线补充分析_固定FPR分阶段_20261220")
t24 = {}
if os.path.isdir(t24dir):
    t24["summary"] = json.load(open(os.path.join(t24dir, "summary.json"), encoding="utf-8"))
    t24["verification"] = json.load(open(os.path.join(t24dir, "verification.json"), encoding="utf-8"))
    for f in ("fixed_fpr_detail.csv", "p99_detail.csv", "gains_detail.csv"):
        rows = list(csv.reader(open(os.path.join(t24dir, f), encoding="utf-8-sig")))
        t24[f] = {"rows": len(rows) - 1, "header": rows[0]}
    t24["datasets"] = sorted(t24["summary"].get("summary", {}).keys())
agg["T24_eight_dataset_analysis"] = t24
agg["notes"] += [
    "臂级均值为描述性汇总（由per_seed聚合）；正式配对Holm检验族以各组预注册summary为准（official_summary_ref），本汇总不重定义检验族。",
    "G1-G4论文权威口径为核定标签重评分（T11_delivery_prep/corrected/），本表G1-G4为原标签per_seed口径，两者不混排。",
    "发散FAILED全部保留登记（failed_registry），不用零分不补造；共同有效种子完成率见各组completion_rate与arm_stats.seeds。",
    "T24八数据集三分析引用Codex复核包（fixed_fpr/p99/gains），不重做；早段异质性三分见其报告与summary。",
    "T19放行（scores_max不allclose隔离+rules未独立标定）、T20留负荷pending_review、DS08c/T19多种子未放行——Codex放行边界，本汇总仅标注现状。"]
json.dump(agg, open(os.path.join(OUT, "t11_full_stats_aggregate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
with open(os.path.join(OUT, "t11_runs_long.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(runs_csv[0].keys())); w.writeheader(); w.writerows(runs_csv)
with open(os.path.join(OUT, "t11_failed_registry.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["group", "tag", "seed", "diverged_epoch", "final_loss", "status"])
    w.writeheader(); w.writerows(agg["failed_registry"])
print("groups:", len(agg["groups"]), "failed:", len(agg["failed_registry"]), "runs:", len(runs_csv))
for g, e in agg["groups"].items():
    print(" %-28s cfg=%2d conv=%2d fail=%d rate=%s arms=%s" % (
        g, e["n_configs"], e["n_converged_runs"], e["n_failed"],
        ("%.2f" % e["completion_rate"]) if e["completion_rate"] is not None else "NA",
        {a: s["n"] for a, s in e["arm_stats_descriptive"].items()}))
print("T24 datasets:", t24.get("datasets"))
