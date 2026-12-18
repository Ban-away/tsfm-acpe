# -*- coding: utf-8 -*-
"""t10: G1-G4 统计独立复算（本地，不依赖服务器）。

输入（只读）:
  - 各组 per_seed/*.json(+FAILED) / configs/*.json / raw_scores/*.npz / logs / checkpoints
  - 复用臂: ../E3_工况处理四臂/e3_{D_film,A_none}_seed*.json + raw_scores_*.npz + e3_fixed_rule_scores.json
  - restoreIN: G3_norm_identity/summary/restoreIN_archive_verification.json（t1核验件，源在服务器）
  - cc参考: ../三态C0_微调价值_2026-11-26/raw_json/runs/full_validation/p0_unified_cc_DS02_s*.json
  - 既有汇总（仅用于交叉核对，不作为输入数据源）: G*/summary/g*_summary.json

复算内容:
  1) 新run: 由 raw npz 独立复算 max 聚合分数(sq_half重建)、P99阈值、混淆矩阵、F1/prec/rec/fpr、
     auc_full/auc_late/pr_auc_full/pr_auc、paper5_full 及全部综合得分，与 per_seed 逐项核对;
  2) 复用臂: E3 npz 复算 pr_auc_full/auc_full/auc_late(晚段标签取自新run npz,先逐位核对标签一致)、
     由TP/FP/FN/TN复算工作点指标、paper5_full; config/seed 与主协议核对;
  3) 统计: 均值/样本std(ddof1)/总体std(ddof0)/逐种子差值(未舍入)/均值差/差std/配对t/df/p/族内Holm;
     发散listwise剔除并显式报告n; 臂发散>=2种子降级描述性(预注册规则);
  4) 与既有 g*_summary.json 交叉核对(均值/std/检验统计量)。

输出: 本目录 g{1..4}_summary_recomputed.json + t10_verification.json + 各表 md。
图表由 t10_figures.py 只读 recomputed summary 生成。
"""
import json, os, sys
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
E3 = os.path.abspath(os.path.join(ROOT, "..", "E3_工况处理四臂"))
CC = os.path.abspath(os.path.join(ROOT, "..", "三态C0_微调价值_2026-11-26", "raw_json", "runs", "full_validation"))
SEEDS = [42, 123, 456, 789, 2024]
TEST = [11, 14, 15, 20]
N_TEST = 33692
METRICS = ["paper5_full", "auc_late", "auc_full", "pr_auc_full", "f1", "prec", "rec", "fpr"]
MAIN_CFG = {"W": 60, "STR": 60, "EP": 300, "BS": 64, "LATENT": 64, "BETA": 0.001,
            "WD": 0.001, "LR_ENC": 0.001, "LR_HEAD": 0.005, "GRAD_CLIP": 1.0,
            "LOSS_TYPE": "mae", "DROP": 0.2}

ISSUES = []      # 硬性问题（门禁失败）
NOTES = []       # 口径/限制说明

def issue(msg):
    ISSUES.append(msg); print("[ISSUE]", msg)

def note(msg):
    NOTES.append(msg)

def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def jdump(obj, p):
    with open(p, "w", encoding="utf-8", newline="") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = [0.0] * m; prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, (m - rank) * pvals[idx]); adj[idx] = min(1.0, prev)
    return adj

def close(a, b, atol=1e-8, rtol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= atol + rtol * abs(b)

# ---------------------------------------------------------------- 新run复算
def recompute_new_run(group, tag):
    """由 npz 独立复算全部主指标并与 per_seed 核对。返回 (metrics, meta, verify)。"""
    gdir = os.path.join(ROOT, group)
    ps = jload(os.path.join(gdir, "per_seed", tag + ".json"))
    cfg = jload(os.path.join(gdir, "configs", tag + ".json"))
    z = np.load(os.path.join(gdir, "raw_scores", tag + ".npz"))
    v = {"tag": tag, "group": group}
    # 完整性
    need = {"scores", "y", "ye", "yl", "units", "wt", "sq_half", "val_scores", "val_sq_half"}
    v["npz_keys_ok"] = need <= set(z.files)
    v["n_test"] = int(len(z["scores"]))
    v["converged"] = bool(ps["converged"])
    v["log_exists"] = os.path.getsize(os.path.join(gdir, "logs", tag + ".log")) > 0
    v["ckpt_exists"] = os.path.exists(os.path.join(gdir, "checkpoints", tag + ".head.pt"))
    if not (v["npz_keys_ok"] and v["n_test"] == N_TEST and v["converged"] and v["log_exists"] and v["ckpt_exists"]):
        issue(f"{tag}: 完整性检查失败 {v}")
    # 协议核对
    cfg_ok = all(cfg.get(k) == val for k, val in MAIN_CFG.items())
    cfg_ok &= cfg["head_clip"] is False and cfg["train_windows"] == 1715 and cfg["val_windows"] == 427
    cfg_ok &= cfg["dataset"] == "DS02" and cfg["train_units"] == [2, 5, 10, 16, 18] and cfg["test_units"] == TEST
    cfg_ok &= cfg["args"]["seed"] == ps["seed"] and cfg["args"]["exp"] == "finetune"
    v["config_ok"] = bool(cfg_ok)
    v["commit"] = cfg["commit"]
    if not cfg_ok:
        issue(f"{tag}: config 与主协议不一致")
    # 臂专属核对
    arm_checks = {}
    if group == "G1_film_branch":
        if tag.startswith("g1_scale"):
            arm_checks = {"film_mode": cfg["film_mode"] == "scale", "film_params_320": ps["film_param_count"] == 320,
                          "no_film_false": cfg["args"]["no_film"] is False}
        elif tag.startswith("g1_shift"):
            arm_checks = {"film_mode": cfg["film_mode"] == "shift", "film_params_320": ps["film_param_count"] == 320,
                          "no_film_false": cfg["args"]["no_film"] is False}
        elif tag.startswith("g1_no"):
            arm_checks = {"no_film_true": cfg["args"]["no_film"] is True, "BS64": cfg["BS"] == 64}
    elif group == "G2_strict_vae":
        vm = "deterministic" if tag.startswith("g2_det") else "sample_nokl"
        arm_checks = {"vae_mode": cfg["vae_mode"] == vm, "KL_WEIGHT_0": cfg["KL_WEIGHT"] == 0.0,
                      "head_clip_false": cfg["head_clip"] is False}
    elif group == "G3_norm_identity":
        arm_checks = {"input_norm_perwindow": cfg["input_norm"] == "perwindow"}
    elif group == "G4_mod_position":
        pos = {"concat": "input-concat", "resid": "output-residual"}[tag.split("_")[1]]
        arm_checks = {"mod_position": cfg["mod_position"] == pos, "input_norm_global": cfg["input_norm"] == "global"}
    v["arm_checks"] = arm_checks
    if not all(arm_checks.values()):
        issue(f"{tag}: 臂专属核对失败 {arm_checks}")
    # sq_half 重建 max 分数（float32 半窗均值 → 全窗均值 → 通道max）
    scores = z["scores"]
    rec_max = ((z["sq_half"][:, :, 0].astype(np.float64) + z["sq_half"][:, :, 1].astype(np.float64)) / 2).max(axis=1)
    d = np.abs(rec_max - scores.astype(np.float64))
    v["sqhalf_rebuild_max_abs_diff"] = float(d.max())
    v["sqhalf_rebuild_ok"] = bool(np.allclose(rec_max, scores, rtol=2e-4, atol=1e-7))
    if not v["sqhalf_rebuild_ok"]:
        issue(f"{tag}: sq_half 重建 max 分数超差 max_diff={d.max()}")
    # 阈值
    thr = float(np.percentile(z["val_scores"], 99))
    v["thr_recomputed"] = thr
    v["thr_per_seed"] = ps["threshold_p99_value"]
    v["thr_diff"] = abs(thr - ps["threshold_p99_value"])
    if v["thr_diff"] > 1e-12:
        issue(f"{tag}: P99 阈值复算不一致 diff={v['thr_diff']}")
    # 工作点指标（用 npz 原始 scores，与 runner 同一 float32 数组）
    y = z["y"].astype(bool); yl = z["yl"].astype(bool); ye = z["ye"].astype(bool)
    pred = scores > thr
    TP = int((pred & y).sum()); FP = int((pred & ~y).sum())
    FN = int((~pred & y).sum()); TN = int((~pred & ~y).sum())
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = FP / (FP + TN) if FP + TN else 0.0
    fnr = FN / (FN + TP) if FN + TP else 0.0
    acc = (TP + TN) / (TP + FP + FN + TN)
    auc_late = float(roc_auc_score(yl, scores))
    auc_full = float(roc_auc_score(y, scores))
    pr_auc_full = float(average_precision_score(y, scores))
    pr_auc = float(average_precision_score(yl, scores))
    ehm = ye | (~y)
    auc_early = float(roc_auc_score(ye[ehm], scores[ehm]))
    pr_auc_early = float(average_precision_score(ye[ehm], scores[ehm]))
    m = {"f1": f1, "prec": prec, "rec": rec, "fpr": fpr, "fnr": fnr, "acc": acc,
         "TP": TP, "FP": FP, "FN": FN, "TN": TN,
         "auc_late": auc_late, "auc_full": auc_full, "auc_early": auc_early,
         "pr_auc_early": pr_auc_early, "pr_auc": pr_auc, "pr_auc_full": pr_auc_full,
         "paper5_full": (f1 + pr_auc_full + auc_late + prec + (1 - fpr)) / 5,
         "paper5": (f1 + pr_auc + auc_late + prec + (1 - fpr)) / 5,
         "composite_8": (auc_late + auc_full + f1 + prec + rec + acc + (1 - fpr) + (1 - fnr)) / 8,
         "composite_5": (auc_late + auc_full + f1 + acc + (1 - fpr)) / 5}
    # 与 per_seed 逐项核对
    pm = ps["primary_metrics"]
    diffs = {}
    for k, val in m.items():
        if k in pm:
            diffs[k] = abs(val - pm[k])
            bad = (val != pm[k]) if k in ("TP", "FP", "FN", "TN") else (abs(val - pm[k]) > 1e-8)
            if bad:
                issue(f"{tag}: 指标 {k} 复算={val} per_seed={pm[k]}")
    v["metric_max_abs_diff"] = float(max(diffs.values())) if diffs else None
    v["metric_diffs"] = {k: float(x) for k, x in diffs.items()}
    meta = {"seed": ps["seed"], "commit": cfg["commit"], "thr_p99": thr,
            "train_seconds": ps["train_seconds"], "eval_seconds": ps.get("eval_seconds"),
            "film_params": ps["film_param_count"], "head_params": ps["head_param_count"],
            "extra_params": ps.get("extra_param_count"), "mod_position": ps.get("mod_position"),
            "film_response": ps.get("film_response_val"), "posterior": ps.get("posterior_val"),
            "final_loss": ps["final_loss"]}
    return m, meta, v, {"y": y, "yl": yl, "ye": ye, "units": z["units"], "wt": z["wt"]}

def load_failed(group, tag):
    p = os.path.join(ROOT, group, "per_seed", tag + ".FAILED.json")
    if not os.path.exists(p):
        return None
    j = jload(p)
    return {"diverged": True, "diverged_epoch": j.get("diverged_epoch"),
            "final_loss": str(j.get("final_loss")), "status": j.get("status"),
            "n_loss_curve": len(j.get("loss_curve", [])), "source": "new_run_diverged"}

# ---------------------------------------------------------------- E3 复用臂复算
def recompute_e3(arm, seed, ref_labels):
    """arm: D_film / A_none。ref_labels: 新run npz 的 y/yl/units（先核对标签逐位一致）。"""
    j = jload(os.path.join(E3, f"e3_{arm}_seed{seed}.json"))
    cfg = j["config"]
    cfg_ok = all(cfg.get(k) == v for k, v in MAIN_CFG.items())
    seed_ok = j["seed"] == seed
    z = np.load(os.path.join(E3, f"raw_scores_{arm}_seed{seed}.npz"))
    scores = np.concatenate([z[f"scores_{u}"] for u in TEST])
    y_e3 = np.concatenate([z[f"labels_{u}"] for u in TEST]).astype(bool)
    labels_match = bool(np.array_equal(y_e3, ref_labels["y"]))
    if not labels_match:
        issue(f"E3 {arm} seed{seed}: 标签与新run不一致")
    if not (cfg_ok and seed_ok):
        if not (arm == "A_none" and seed == 456):
            issue(f"E3 {arm} seed{seed}: config_ok={cfg_ok} seed_ok={seed_ok}")
    m = j["all_scores"]["max_P99"]
    # 由混淆计数复算工作点指标
    TP, FP, FN, TN = m["TP"], m["FP"], m["FN"], m["TN"]
    prec = TP / (TP + FP); rec = TP / (TP + FN)
    f1 = 2 * prec * rec / (prec + rec); fpr = FP / (FP + TN)
    cm_ok = all(close(x, m[k]) for k, x in [("f1", f1), ("prec", prec), ("rec", rec), ("fpr", fpr)])
    if not cm_ok:
        issue(f"E3 {arm} seed{seed}: 混淆计数复算工作点指标不一致")
    if TP + FP + FN + TN != N_TEST:
        issue(f"E3 {arm} seed{seed}: 测试窗数 {TP+FP+FN+TN} != {N_TEST}")
    # npz 复算 AUC/AP（晚段标签用新run yl，已核对全段标签逐位一致）
    auc_full = float(roc_auc_score(y_e3, scores))
    auc_late = float(roc_auc_score(ref_labels["yl"], scores))
    pr_full = float(average_precision_score(y_e3, scores))
    p5f = (f1 + pr_full + auc_late + prec + (1 - fpr)) / 5
    auc_late_diff = abs(auc_late - m["auc_late"])
    auc_full_diff = abs(auc_full - m["auc_full"])
    if auc_late_diff > 1e-8 or auc_full_diff > 1e-8:
        issue(f"E3 {arm} seed{seed}: AUC复算不一致 late_diff={auc_late_diff} full_diff={auc_full_diff}")
    return {"seed": seed, "config_ok": bool(cfg_ok), "seed_ok": bool(seed_ok),
            "labels_match_new_run": labels_match, "confusion_recompute_ok": bool(cm_ok),
            "use_film": cfg.get("use_film"), "use_vae": cfg.get("use_vae"),
            "BS": cfg.get("BS"), "head_clip": cfg.get("head_clip", "absent(pre-head-clip runner)"),
            "f1": f1, "prec": prec, "rec": rec, "fpr": fpr,
            "auc_late": auc_late, "auc_full": auc_full, "pr_auc_full": pr_full,
            "paper5_full": p5f, "auc_late_diff_vs_json": auc_late_diff,
            "auc_full_diff_vs_json": auc_full_diff,
            "source": f"e3_{arm}(npz复算)"}

# ---------------------------------------------------------------- 统计
def arm_stats(arms, arm, keys):
    out = {}
    avail = [s for s in SEEDS if not arms[arm][s].get("diverged")]
    for k in keys:
        vals = [arms[arm][s].get(k) for s in avail]
        vals = [x for x in vals if x is not None]
        v = np.array(vals, dtype=float)
        out[k] = {"per_seed": {str(s): (float(arms[arm][s][k]) if (not arms[arm][s].get("diverged") and k in arms[arm][s]) else "DIV")
                               for s in SEEDS},
                  "n_available": len(v),
                  "mean": float(v.mean()) if len(v) else None,
                  "std_sample_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                  "std_pop_ddof0": float(v.std(ddof=0)) if len(v) else None}
    return out

def paired(arms, a, b, metric, descriptive_only):
    seeds = [s for s in SEEDS if not arms[a][s].get("diverged") and not arms[b][s].get("diverged")
             and metric in arms[a][s] and metric in arms[b][s]]
    x = np.array([arms[a][s][metric] for s in seeds], dtype=float)
    y = np.array([arms[b][s][metric] for s in seeds], dtype=float)
    diff = x - y
    rec = {"a": a, "b": b, "metric": metric, "n": len(seeds), "seeds_used": seeds,
           "excluded_seeds": [s for s in SEEDS if s not in seeds],
           "per_seed_diff": {str(s): float(d) for s, d in zip(seeds, diff)},
           "mean_diff": float(diff.mean()) if len(diff) else None,
           "std_diff_ddof1": float(diff.std(ddof=1)) if len(diff) > 1 else None,
           "direction_a_gt_b": int((diff > 0).sum()),
           "descriptive_only": bool(descriptive_only.get(a) or descriptive_only.get(b) or len(seeds) < 3)}
    if len(seeds) >= 3:
        t, p = stats.ttest_rel(x, y)
        rec.update({"t": float(t), "df": len(seeds) - 1, "p_raw": float(p)})
    else:
        rec.update({"t": None, "df": None, "p_raw": None, "note": "n<3 或臂降级，仅描述"})
    return rec

def apply_holm(tests, family):
    testable = [c for c in tests if c["p_raw"] is not None and not c["descriptive_only"]]
    for c, adj in zip(testable, holm([c["p_raw"] for c in testable])):
        c["p_holm"] = float(adj); c["significant_holm_0.05"] = bool(adj < 0.05)
    for c in tests:
        c["family"] = family
        c.setdefault("p_holm", None); c.setdefault("significant_holm_0.05", None)
    return tests

def diverged_flags(arms):
    dc = {a: sum(1 for s in SEEDS if arms[a][s].get("diverged")) for a in arms}
    do = {a: dc[a] >= 2 for a in arms}
    return dc, do

# ---------------------------------------------------------------- 主流程
def main():
    verif = {"task": "t10 统计独立复算", "seeds": SEEDS, "test_units": TEST,
             "primary_metric": "paper5_full@max_P99（G3主比较=auc_late@max）",
             "runs": [], "reuse": {}, "crosscheck": {}, "issues": ISSUES, "notes": NOTES}

    # ---- 新run全量复算（含标签一致性基准）
    new = {}   # tag -> (metrics, meta)
    ref_labels = None
    groups = {"G1_film_branch": [f"g1_scale_s{s}" for s in SEEDS] + [f"g1_shift_s{s}" for s in SEEDS if s != 42] + ["g1_no_s456"],
              "G2_strict_vae": [f"g2_det_s{s}" for s in SEEDS] + [f"g2_sampnokl_s{s}" for s in SEEDS],
              "G3_norm_identity": [f"g3_perwin_s{s}" for s in SEEDS],
              "G4_mod_position": [f"g4_concat_s{s}" for s in SEEDS] + [f"g4_resid_s{s}" for s in SEEDS]}
    # 注意 g1_no_s456 为 FAILED（发散），单独处理
    groups["G1_film_branch"].remove("g1_no_s456")
    for g, tags in groups.items():
        for tag in tags:
            m, meta, v, labels = recompute_new_run(g, tag)
            new[tag] = (m, meta)
            verif["runs"].append(v)
            if ref_labels is None:
                ref_labels = labels
                verif["label_reference"] = tag
            else:
                same = all(np.array_equal(labels[k], ref_labels[k]) for k in ("y", "yl", "ye", "units", "wt"))
                v["labels_identical_to_reference"] = bool(same)
                if not same:
                    issue(f"{tag}: 标签/机组/时间索引与基准不一致")
    print(f"新run复算完成: {len(new)} 个（含全部收敛run）")

    # ---- FAILED 记录（不删除、不补造）
    failed = {}
    for g, tags in [("G1_film_branch", ["g1_shift_s42", "g1_no_s456"]),
                    ("G4_mod_position", [f"g4_repr_s{s}" for s in SEEDS])]:
        for tag in tags:
            f = load_failed(g, tag)
            if f is None:
                issue(f"{tag}: 缺少 FAILED 记录")
            else:
                failed[tag] = f
    verif["failed_runs"] = failed

    # ---- E3 复用臂复算 + 与 t2 核验件/统一分核对
    e3v = jload(os.path.join(ROOT, "G1_film_branch", "summary", "e3_reuse_verification.json"))
    fixed = jload(os.path.join(E3, "e3_fixed_rule_scores.json"))
    reuse = {}
    for arm in ("D_film", "A_none"):
        rows = []
        for i, s in enumerate(SEEDS):
            r = recompute_e3(arm, s, ref_labels)
            ref = e3v[arm][i]
            r["diff_vs_t2_p5f"] = abs(r["paper5_full"] - ref["paper5_full_recomputed"])
            r["diff_vs_t2_pr"] = abs(r["pr_auc_full"] - ref["pr_auc_full_recomputed"])
            r["fixed_ref"] = fixed[arm]["fixed_per_seed"][i]
            r["diff_vs_fixed_ref"] = abs(r["paper5_full"] - r["fixed_ref"])
            if r["diff_vs_t2_p5f"] > 1e-8 or r["diff_vs_t2_pr"] > 1e-8:
                issue(f"E3 {arm} s{s}: 与t2核验件不一致 {r['diff_vs_t2_p5f']}")
            # 统一分固定值为4位小数归档值（老3种子PR-AUC取自原E3运行实际值），沿用t2预注册核对门限5e-4
            if r["diff_vs_fixed_ref"] > 5e-4:
                issue(f"E3 {arm} s{s}: 与统一分固定值差 {r['diff_vs_fixed_ref']} > 5e-4")
            if arm == "A_none" and s == 456:
                r["known_deviation"] = "BS8归档；经captain批准BS64补跑(g1_no_s456)替换入F1aux，该补跑ep34发散→no臂n=4；BS8仅敏感性"
            rows.append(r)
        reuse[arm] = rows
    verif["reuse"]["E3"] = reuse
    # restoreIN（t1核验件，源json在服务器；本地复算均值/std并核对）
    rin = jload(os.path.join(ROOT, "G3_norm_identity", "summary", "restoreIN_archive_verification.json"))
    rin_vals = np.array([r["auc_late_max"] for r in rin["per_seed"]])
    rin_seeds_ok = [r["seed"] for r in rin["per_seed"]] == SEEDS
    rin_cfg_ok = all(r["config_matches_main"] for r in rin["per_seed"])
    mean_ok = close(float(rin_vals.mean()), 0.8627142999819142, 1e-12)
    std0_ok = close(float(rin_vals.std(ddof=0)), 0.006198250627593801, 1e-12)
    std1_ok = close(float(rin_vals.std(ddof=1)), 0.006929854872440237, 1e-12)
    if not (rin_seeds_ok and rin_cfg_ok and mean_ok and std0_ok and std1_ok):
        issue("restoreIN 核验件复算不一致")
    verif["reuse"]["restoreIN"] = {"seeds_ok": rin_seeds_ok, "config_matches_main_all": rin_cfg_ok,
                                   "auc_late_mean": float(rin_vals.mean()),
                                   "std_ddof1": float(rin_vals.std(ddof=1)), "std_ddof0": float(rin_vals.std(ddof=0)),
                                   "has_pr_auc": False, "npz_available": False,
                                   "note": "源json在服务器(full_validation/ablation_unified_v3_*)；本地仅核验件，主比较只用auc_late(F3)"}
    note("full VAE(G2基准)=full FiLM(G1/G4基准)=E3 D_film 同一组运行（主配置即full VAE+full FiLM）")
    note("统一分固定值为4位小数归档值（老3种子PR-AUC取自原E3运行实际值，新2种子npz复算）；npz复算与固定值最大差5.24e-5(D_film s456)，在t2核对门限5e-4内")
    note("E3归档config无head_clip字段（早于该flag的runner）；t2已核验E3与主协议一致，head不裁剪")
    note("E3 npz无晚段标签yl；auc_late复算用新run npz的yl（先逐位核对全段标签一致，标签由协议固定）")

    # ---- 组装各臂逐种子值
    def e3_row(arm, s):
        r = reuse[arm][SEEDS.index(s)]
        return {k: r[k] for k in METRICS} | {"source": r["source"]}

    arms_g1 = {"full": {}, "scale": {}, "shift": {}, "no": {}, "no_bs8_sensitivity": {}}
    for s in SEEDS:
        arms_g1["full"][s] = e3_row("D_film", s)
        arms_g1["no_bs8_sensitivity"][s] = e3_row("A_none", s)
        arms_g1["no"][s] = dict(arms_g1["no_bs8_sensitivity"][s])
        for arm in ("scale", "shift"):
            tag = f"g1_{arm}_s{s}"
            if tag in new:
                arms_g1[arm][s] = {k: new[tag][0][k] for k in METRICS} | {"source": "new_run(npz复算)"}
            else:
                arms_g1[arm][s] = dict(failed[tag])
    arms_g1["no"][456] = dict(failed["g1_no_s456"])  # BS64补跑发散，替换后该种子不可用

    arms_g2 = {"full": {}, "det": {}, "sampnokl": {}}
    for s in SEEDS:
        arms_g2["full"][s] = e3_row("D_film", s)
        for arm in ("det", "sampnokl"):
            tag = f"g2_{arm}_s{s}"
            arms_g2[arm][s] = {k: new[tag][0][k] for k in METRICS} | {"source": "new_run(npz复算)"}

    arms_g3 = {"main": {}, "restoreIN": {}, "perwin": {}}
    for i, s in enumerate(SEEDS):
        arms_g3["main"][s] = e3_row("D_film", s)
        arms_g3["restoreIN"][s] = {"auc_late": rin["per_seed"][i]["auc_late_max"],
                                   "source": "v3归档(仅晚段AUC,缺PR-AUC无npz)"}
        tag = f"g3_perwin_s{s}"
        arms_g3["perwin"][s] = {k: new[tag][0][k] for k in METRICS} | {"source": "new_run(npz复算)"}

    arms_g4 = {"latent": {}, "concat": {}, "repr": {}, "resid": {}}
    for s in SEEDS:
        arms_g4["latent"][s] = e3_row("D_film", s)
        for arm in ("concat", "resid"):
            tag = f"g4_{arm}_s{s}"
            arms_g4[arm][s] = {k: new[tag][0][k] for k in METRICS} | {"source": "new_run(npz复算)"}
        arms_g4["repr"][s] = dict(failed[f"g4_repr_s{s}"])

    # ---- 各组 summary
    def build(group, arms, keys_per_arm, primary):
        dc, do = diverged_flags(arms)
        s = {"experiment": group, "primary_metric": primary, "seeds": SEEDS,
             "recomputed_by": "t10_recompute.py（npz独立复算，非转抄per_seed）",
             "arms": {a: arm_stats(arms, a, keys_per_arm.get(a, METRICS)) for a in arms},
             "diverged_count": dc, "descriptive_only_arms": do,
             "failures": {t: f for t, f in failed.items() if t.startswith(f"g{group[1]}_")},
             "divergence_rule": "预注册：发散种子listwise剔除并显式报告n；臂发散>=2种子降级描述性；不静默删除不换配置重跑"}
        return s, do

    g1, do1 = build("G1_film_branch", arms_g1, {"no_bs8_sensitivity": METRICS}, "paper5_full@max_P99")
    g1["failures"] = {k: failed[k] for k in ("g1_shift_s42", "g1_no_s456")}
    g1["note_no_s456"] = "原归档e3_A_none_seed456为BS8；经captain批准按主协议BS64补跑(g1_no_s456)替换入F1aux正式检验；补跑ep34发散→no臂n=4；BS8值仅作敏感性参考。"
    g1["tests"] = {
        "F1": apply_holm([paired(arms_g1, "full", "scale", "paper5_full", do1),
                          paired(arms_g1, "full", "shift", "paper5_full", do1),
                          paired(arms_g1, "scale", "shift", "paper5_full", do1)], "F1"),
        "F1aux": apply_holm([paired(arms_g1, "no", "full", "paper5_full", do1),
                             paired(arms_g1, "no", "scale", "paper5_full", do1),
                             paired(arms_g1, "no", "shift", "paper5_full", do1)], "F1aux")}
    bs8 = [paired(arms_g1, "no_bs8_sensitivity", a, "paper5_full", do1) for a in ("full", "scale", "shift")]
    for c in bs8:
        c["family"] = "F1aux_BS8_sensitivity_descriptive_only"
    g1["tests"]["F1aux_BS8_sensitivity"] = bs8
    g1["branch_params"] = {"full": 640, "scale": 320, "shift": 320, "no": 0}
    g1["run_meta"] = {t: new[t][1] for t in new if t.startswith("g1_")}

    g2, do2 = build("G2_strict_vae", arms_g2, {}, "paper5_full@max_P99")
    g2["failures"] = {}
    g2["tests"] = {"F2": apply_holm([paired(arms_g2, "full", "det", "paper5_full", do2),
                                     paired(arms_g2, "full", "sampnokl", "paper5_full", do2),
                                     paired(arms_g2, "det", "sampnokl", "paper5_full", do2)], "F2")}
    g2["note"] = "严格臂KL_WEIGHT=0且不连入损失图；head_clip=false全臂核验；旧noVAE(KL=0.5||mu||^2!=0,head裁剪)混杂口径不入主表。full VAE基准=E3 D_film。"
    g2["posterior_analysis"] = {arm: {str(s): new[f"g2_{arm}_s{s}"][1]["posterior"] for s in SEEDS}
                                for arm in ("det", "sampnokl")}
    g2["run_meta"] = {t: new[t][1] for t in new if t.startswith("g2_")}

    g3, do3 = build("G3_norm_identity", arms_g3, {"restoreIN": ["auc_late"]}, "auc_late@max(F3主); paper5_full@max_P99(F3b补充)")
    g3["failures"] = {}
    g3["tests"] = {"F3": apply_holm([paired(arms_g3, "main", "restoreIN", "auc_late", do3),
                                     paired(arms_g3, "main", "perwin", "auc_late", do3),
                                     paired(arms_g3, "restoreIN", "perwin", "auc_late", do3)], "F3")}
    f3b = [paired(arms_g3, "main", "perwin", "paper5_full", do3)]
    for c in f3b:
        c["family"] = "F3b_single_test"
        if c["p_raw"] is not None and not c["descriptive_only"]:
            c["p_holm"] = c["p_raw"]; c["significant_holm_0.05"] = c["p_raw"] < 0.05
    g3["tests"]["F3b"] = f3b
    g3["table_2x2"] = {"global+ID": "main(复用E3 D_film)", "global+IN": "restoreIN(复用v3,仅auc_late)",
                       "perwindow+ID": "perwin(新run)", "perwindow+IN": "原生路径(可选,未运行)"}
    g3["note"] = "restoreIN缺PR-AUC无npz→F3主比较仅晚段AUC(任务书§5.2)；逐窗统计不恢复，评分在逐窗标准化空间；工况向量仍全局标准化(单因素)。"
    g3["run_meta"] = {t: new[t][1] for t in new if t.startswith("g3_")}

    g4, do4 = build("G4_mod_position", arms_g4, {}, "paper5_full@max_P99")
    g4["failures"] = {k: failed[k] for k in failed if k.startswith("g4_")}
    g4["tests"] = {"F4": apply_holm([paired(arms_g4, "latent", "concat", "paper5_full", do4),
                                     paired(arms_g4, "latent", "repr", "paper5_full", do4),
                                     paired(arms_g4, "latent", "resid", "paper5_full", do4)], "F4"),
                   "F4aux": apply_holm([paired(arms_g4, "concat", "repr", "paper5_full", do4),
                                        paired(arms_g4, "concat", "resid", "paper5_full", do4),
                                        paired(arms_g4, "repr", "resid", "paper5_full", do4)], "F4aux")}
    # Holm口径说明：repr臂5/5发散降级描述性(n=0)，不可检验比较不参与族内Holm（与t5既有口径一致）；
    # 另附保守口径（不可检验比较按p=1计入Holm(3)）作敏感性。
    def holm_conservative(tests):
        pv = [c["p_raw"] if (c["p_raw"] is not None and not c["descriptive_only"]) else 1.0 for c in tests]
        return holm(pv)
    g4["holm_sensitivity_conservative"] = {}
    for fam in ("F4", "F4aux"):
        adj = holm_conservative(g4["tests"][fam])
        g4["holm_sensitivity_conservative"][fam] = [
            {"a": c["a"], "b": c["b"], "p_holm_conservative": float(a)} for c, a in zip(g4["tests"][fam], adj)]
    note("F4/F4aux：repr臂n=0不可检验，主口径Holm仅对可检验比较（与t5一致）；保守Holm(3)(不可检验按p=1)见g4_summary_recomputed.json敏感性段，两种口径结论相同")
    # cc 参考臂（本地源json独立复核）
    cc = {}
    for s in SEEDS:
        p = os.path.join(CC, f"p0_unified_cc_DS02_s{s}.json")
        j = jload(p)
        r = j["finetune_c0"]
        m = r["all_score_results"]["max_P99"]
        cc[str(s)] = {"paper5_full": m["paper5_full"], "auc_late": m["auc_late"],
                      "head_clip": r["config"]["head_clip"]}
    g4["cc_reference_headconcat_headclip_true"] = cc
    g4["note"] = "cc臂为head-concat+head_clip=true历史口径(本地源json复核)，仅作附加参考不入F4；等容量对照未做→性能结论限定当前实现；repr臂5/5发散→位置选择首先是稳定性问题。"
    g4["run_meta"] = {t: new[t][1] for t in new if t.startswith("g4_")}
    # 开销（相对resid臂均值；resid与latent开销相同，latent为E3复用计时不可直接比）
    ov = {}
    base_train = np.mean([new[f"g4_resid_s{s}"][1]["train_seconds"] for s in SEEDS])
    base_eval = np.mean([new[f"g4_resid_s{s}"][1]["eval_seconds"] for s in SEEDS])
    for arm in ("concat", "resid"):
        tr = np.mean([new[f"g4_{arm}_s{s}"][1]["train_seconds"] for s in SEEDS])
        ev = np.mean([new[f"g4_{arm}_s{s}"][1]["eval_seconds"] for s in SEEDS])
        ov[arm] = {"mean_train_seconds": float(tr), "mean_eval_seconds": float(ev),
                   "train_overhead_vs_resid": float(tr / base_train - 1),
                   "eval_overhead_vs_resid": float(ev / base_eval - 1)}
    g4["overhead"] = {"baseline": "resid臂5种子均值（与latent开销相同；latent为E3复用，计时不直接可比）", "arms": ov}

    summaries = {"g1": g1, "g2": g2, "g3": g3, "g4": g4}
    for k, s in summaries.items():
        jdump(s, os.path.join(HERE, f"{k}_summary_recomputed.json"))

    # ---- 与既有汇总交叉核对
    cross = {}
    exist_files = {"g1": ("G1_film_branch", "g1_summary.json"), "g2": ("G2_strict_vae", "g2_summary.json"),
                   "g3": ("G3_norm_identity", "g3_summary.json"), "g4": ("G4_mod_position", "g4_summary.json")}
    for k, (grp, fn) in exist_files.items():
        old = jload(os.path.join(ROOT, grp, "summary", fn))
        rec = {"arm_field_max_diff": {}, "test_field_max_diff": {}, "mismatches": []}
        mine = summaries[k]
        for a in old["arms"]:
            if a not in mine["arms"]:
                rec["mismatches"].append(f"臂缺失 {a}"); continue
            for mk in old["arms"][a]:
                oa, na = old["arms"][a][mk], mine["arms"][a][mk]
                for fld in ("mean", "std_sample_ddof1", "std_pop_ddof0", "n_available"):
                    ov_, nv_ = oa.get(fld), na.get(fld)
                    if ov_ is None and nv_ is None:
                        continue
                    if not close(nv_, ov_, 1e-9, 1e-7):
                        rec["mismatches"].append(f"{a}.{mk}.{fld}: old={ov_} new={nv_}")
                    elif isinstance(ov_, float):
                        key = f"{a}.{mk}.{fld}"
                        rec["arm_field_max_diff"][key] = abs(nv_ - ov_)
                for s in SEEDS:
                    ovs, nvs = oa["per_seed"][str(s)], na["per_seed"][str(s)]
                    if isinstance(ovs, float) and isinstance(nvs, float):
                        if not close(nvs, ovs, 1e-9, 1e-7):
                            rec["mismatches"].append(f"{a}.{mk}.seed{s}: old={ovs} new={nvs}")
                    elif ovs != nvs:
                        rec["mismatches"].append(f"{a}.{mk}.seed{s}: old={ovs} new={nvs}")
        for fam, tests in old["tests"].items():
            if fam not in mine["tests"]:
                rec["mismatches"].append(f"族缺失 {fam}"); continue
            for oc in tests:
                nc = next((c for c in mine["tests"][fam] if c["a"] == oc["a"] and c["b"] == oc["b"]), None)
                if nc is None:
                    rec["mismatches"].append(f"{fam} {oc['a']}vs{oc['b']} 缺失"); continue
                for fld in ("n", "mean_diff", "std_diff_ddof1", "t", "df", "p_raw", "p_holm", "direction_a_gt_b"):
                    ov_, nv_ = oc.get(fld), nc.get(fld)
                    if ov_ is None and nv_ is None:
                        continue
                    ok = (nv_ == ov_) if fld in ("n", "df", "direction_a_gt_b") else close(nv_, ov_, 1e-12, 1e-6)
                    if not ok:
                        rec["mismatches"].append(f"{fam} {oc['a']}vs{oc['b']}.{fld}: old={ov_} new={nv_}")
                    elif isinstance(ov_, float) and nv_ is not None:
                        rec["test_field_max_diff"][f"{fam}.{oc['a']}vs{oc['b']}.{fld}"] = abs(nv_ - ov_)
                for s in oc.get("seeds_used", []):
                    od, nd = oc["per_seed_diff"][str(s)], nc["per_seed_diff"][str(s)]
                    if not close(nd, od, 1e-12, 1e-7):
                        rec["mismatches"].append(f"{fam} {oc['a']}vs{oc['b']}.diff_seed{s}: old={od} new={nd}")
        cross[k] = rec
        if rec["mismatches"]:
            issue(f"{k} 交叉核对不一致: {rec['mismatches'][:10]}")
    # cc 参考与 t5 汇总核对
    old4 = jload(os.path.join(ROOT, "G4_mod_position", "summary", "g4_summary.json"))
    for s in SEEDS:
        o, n = old4["cc_reference_headconcat_headclip_true"][str(s)], g4["cc_reference_headconcat_headclip_true"][str(s)]
        if not (close(n["paper5_full"], o["paper5_full"], 1e-12) and close(n["auc_late"], o["auc_late"], 1e-12)):
            issue(f"cc参考 s{s} 与t5汇总不一致")
    verif["crosscheck"] = cross

    # ---- 汇总表（只由 recomputed summary 生成）
    write_tables(summaries, verif)

    verif["all_ok"] = len(ISSUES) == 0
    jdump(verif, os.path.join(HERE, "t10_verification.json"))
    print("=" * 60)
    print("ISSUES:", len(ISSUES))
    for i in ISSUES:
        print(" -", i)
    print("ALL_OK" if not ISSUES else "MISMATCH_FOUND")
    return 0 if not ISSUES else 1

# ---------------------------------------------------------------- 表格
def fmt(v, f=".4f"):
    return format(v, f) if isinstance(v, (int, float)) and v is not None else "—"

def seed_row(st, seeds=SEEDS):
    row = [(f"{st['per_seed'][str(s)]:.4f}" if isinstance(st['per_seed'][str(s)], float) else "DIV") for s in seeds]
    ms = (f"{st['mean']:.4f}±{st['std_sample_ddof1']:.4f} (n={st['n_available']})"
          if st["mean"] is not None and st["std_sample_ddof1"] is not None else
          (f"{st['mean']:.4f} (n={st['n_available']})" if st["mean"] is not None else "NA"))
    return row, ms

def test_table(tests, header="| 族 | 比较 | n | 均值差 | 差std(ddof1) | t | df | p原始 | p_Holm | 显著 | a>b种子数 | 描述性 |"):
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in tests:
        sig = "是" if c.get("significant_holm_0.05") else ("否" if c.get("significant_holm_0.05") is False else "—")
        lines.append(f"| {c['family']} | {c['a']} vs {c['b']} | {c['n']} | {fmt(c['mean_diff'],'+.4f')} "
                     f"| {fmt(c['std_diff_ddof1'])} | {fmt(c['t'],'.3f')} | {fmt(c['df'],'d')} | {fmt(c['p_raw'],'.4g')} "
                     f"| {fmt(c['p_holm'],'.4g')} | {sig} | {c['direction_a_gt_b']}/{c['n']} "
                     f"| {'是' if c['descriptive_only'] else '否'} |")
    return lines

def write_tables(S, verif):
    seeds = SEEDS
    # ---- G1 四臂表
    g1 = S["g1"]
    L = ["# G1 FiLM 单支路消融 —— 四臂汇总（t10 独立复算版，paper5_full@max_P99）", "",
         "> 由 t10_recompute.py 从 raw npz 独立复算（新run与E3复用臂均复算），与 t2 既有汇总交叉核对一致。",
         "> noFiLM s456：原BS8归档→BS64补跑(g1_no_s456)ep34发散，no臂 n=4；BS8仅敏感性。shift s42 ep73发散，shift臂 n=4。", "",
         "| 臂 | " + " | ".join(str(s) for s in seeds) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(seeds) + 1)]
    for a in ("full", "scale", "shift", "no"):
        row, ms = seed_row(g1["arms"][a]["paper5_full"])
        L.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
    L += ["", "## 配对检验（F1 主族 / F1aux 辅助族，族内 Holm；listwise，显式n；差值未舍入）", ""]
    L += test_table(g1["tests"]["F1"] + g1["tests"]["F1aux"])
    L += ["", "判读（预注册§3.5）：F1 三项均不显著 → 不得写“双支路均独立必要”，提示功能冗余；",
          "F1aux no vs full 显著（条件化通路整体有贡献）。shift 在全部共同种子高于 scale（方向一致）。", "",
          "## 支路参数量与训练后响应（验证集工况）", "",
          "| run | film参数 | head参数 | 响应 | 训练耗时(s) |", "|---|---|---|---|---|"]
    for t, meta in sorted(g1["run_meta"].items()):
        fr = ", ".join(f"{k}={v:.4f}" for k, v in (meta["film_response"] or {}).items())
        L.append(f"| {t} | {meta['film_params']} | {meta['head_params']} | {fr} | {meta['train_seconds']:.0f} |")
    L += ["", "## 发散记录（预注册：不静默删除）", ""]
    for t, f in g1["failures"].items():
        L.append(f"- {t}: ep{f['diverged_epoch']} 发散, final_loss={f['final_loss']}")
    L += ["", "## 敏感性（仅描述）", "",
          "noFiLM 原归档 s456=BS8 的 F1aux 配对差见 g1_summary_recomputed.json 的 F1aux_BS8_sensitivity 段（不入正式检验）。"]
    open(os.path.join(HERE, "g1_four_arm_table.md"), "w", encoding="utf-8", newline="").write("\n".join(L))

    # ---- G2 三臂表
    g2 = S["g2"]
    L = ["# G2 严格变分消融 —— 三臂汇总（t10 独立复算版，paper5_full@max_P99）", "",
         "> full VAE 基准=E3 D_film（主配置即full VAE）。严格臂 KL_WEIGHT=0 不连损失图、head_clip=false 全臂核验（configs复算核对）。",
         "> 旧 noVAE（lv置零后KL=0.5‖μ‖²≠0、head裁剪）混杂口径不入主表。10/10 run 收敛。", "",
         "| 臂 | " + " | ".join(str(s) for s in seeds) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(seeds) + 1)]
    for a in ("full", "det", "sampnokl"):
        row, ms = seed_row(g2["arms"][a]["paper5_full"])
        L.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
    L += ["", "## F2 配对检验（族内 Holm3）", ""]
    L += test_table(g2["tests"]["F2"])
    L += ["", "判读（任务书§4.3）：F2 全不显著 → 变分组件写为辅助正则，非主要创新来源；",
          "sample-noKL 与 full 几乎等效（Δ+0.0009）→ KL 约束本身贡献极小。", "",
          "## 后验收缩诊断（验证集）", "",
          "| 臂 | seed | logvar_mean | post_sigma_mean | 解读 |", "|---|---|---|---|---|"]
    for a in ("det", "sampnokl"):
        for s in seeds:
            p = g2["posterior_analysis"][a][str(s)]
            interp = "logvar≈0,σ≈1（无梯度，不收缩）" if a == "det" else "logvar≪0,σ→0（无KL时方差塌缩，近似确定性）"
            L.append(f"| {a} | {s} | {p['logvar_mean']:.3f} | {p['post_sigma_mean']:.5f} | {interp} |")
    open(os.path.join(HERE, "g2_three_arm_table.md"), "w", encoding="utf-8", newline="").write("\n".join(L))

    # ---- G3 2×2 表
    g3 = S["g3"]
    L = ["# G3 输入标准化×内部归一化 2×2 对照（t10 独立复算版）", "",
         "> F3 主指标 auc_late@max（阈值无关；restoreIN 缺 PR-AUC 无 npz，任务书§5.2）；F3b 补充 paper5_full@max_P99（仅 main/perwin，单检验独立族）。",
         "> main=E3 D_film npz复算；restoreIN=v3归档核验件（仅晚段AUC）；perwin=新run npz复算。5/5 收敛。", "",
         "| 输入侧 \\ 编码器内部 | IdentityNorm | InstanceNorm |", "|---|---|---|",
         "| 全局标准化 | main（复用E3） | restoreIN（复用v3，仅auc_late） |",
         "| 逐窗标准化 | perwin（新run） | 原生路径（可选，未运行） |", "",
         "## 晚段 AUC（max，逐种子）", "",
         "| 臂 | " + " | ".join(str(s) for s in seeds) + " | mean±std(ddof1) |",
         "|---|" + "---|" * (len(seeds) + 1)]
    for a in ("main", "restoreIN", "perwin"):
        row, ms = seed_row(g3["arms"][a]["auc_late"])
        L.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
    L += ["", "## F3 配对检验（auc_late，Holm3）", ""]
    L += test_table(g3["tests"]["F3"])
    L += ["", "## F3b 补充（paper5_full@max_P99，单检验）", ""]
    L += test_table(g3["tests"]["F3b"])
    L += ["", "## perwin 工作点指标（P99 固定阈值，npz复算）", "",
          "| run | thr_P99 | f1 | prec | fpr | auc_full | pr_auc_full | paper5_full |",
          "|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        t = f"g3_perwin_s{s}"
        meta = g3["run_meta"][t]
        a = g3["arms"]["perwin"]
        L.append(f"| {t} | {meta['thr_p99']:.6f} | {a['f1']['per_seed'][str(s)]:.4f} | {a['prec']['per_seed'][str(s)]:.4f} "
                 f"| {a['fpr']['per_seed'][str(s)]:.4f} | {a['auc_full']['per_seed'][str(s)]:.4f} "
                 f"| {a['pr_auc_full']['per_seed'][str(s)]:.4f} | {a['paper5_full']['per_seed'][str(s)]:.4f} |")
    L += ["", "## 判读与机制说明", "",
          "- F3 三项全显著且 5/5 方向一致：内部恒等映射必要（main≫restoreIN，Δ+0.1204，与历史归档交叉验证一致）；",
          "  固定 ID 下输入侧全局→逐窗使晚段 AUC 塌至近随机（Δ+0.4674）→ 全局标准化独立必要，窗级绝对量携带退化信息。两因素分离归因，不合并。",
          "- 逐窗标准化在输入侧移除每窗均值/尺度（不恢复），评分在逐窗标准化空间；与编码器内部 InstanceNorm 的区别：作用位置与是否可逆。",
          "- perwin 工作点同步失效（F1≈0.07–0.11，auc_full≈0.518）；工况向量仍全局标准化（单因素对照）。"]
    open(os.path.join(HERE, "g3_2x2_table.md"), "w", encoding="utf-8", newline="").write("\n".join(L))

    # ---- G4 位置表
    g4 = S["g4"]
    L = ["# G4 调制位置对照 —— 四位置汇总（t10 独立复算版，paper5_full@max_P99）", "",
         "> latent 复用 E3 D_film（npz复算）。repr 臂 5/5 早期发散（ep5/7/9/36/49）→ 降级描述性 n=0，不入可检验比较。",
         "> 等容量对照未做 → 性能结论限定当前实现，不得写隐空间普遍最优。", "",
         "| 位置 | " + " | ".join(str(s) for s in seeds) + " | mean±std(ddof1, 可用n) |",
         "|---|" + "---|" * (len(seeds) + 1)]
    for a in ("latent", "concat", "repr", "resid"):
        row, ms = seed_row(g4["arms"][a]["paper5_full"])
        L.append(f"| {a} | " + " | ".join(row) + f" | {ms} |")
    L += ["", "## F4 主族 / F4aux 辅助族（族内 Holm，listwise；repr 不可检验不参与校正，保守口径见 JSON）", ""]
    L += test_table(g4["tests"]["F4"] + g4["tests"]["F4aux"])
    L += ["", "## 参数量与开销（新run；开销相对 resid 臂均值，resid 与 latent 开销相同）", "",
          "| run | 位置 | head参数 | 位置模块参数 | film参数 | 训练(s) | 评测推理(s) |",
          "|---|---|---|---|---|---|---|"]
    for t, meta in sorted(g4["run_meta"].items()):
        ev = f"{meta['eval_seconds']:.1f}" if meta["eval_seconds"] is not None else "—"
        L.append(f"| {t} | {meta['mod_position']} | {meta['head_params']} | {meta['extra_params']} "
                 f"| {meta['film_params']} | {meta['train_seconds']:.0f} | {ev} |")
    L += ["", "| 臂 | 平均训练(s) | 平均评测(s) | 训练开销 | 评测开销 |", "|---|---|---|---|---|"]
    for a, o in g4["overhead"]["arms"].items():
        L.append(f"| {a} | {o['mean_train_seconds']:.0f} | {o['mean_eval_seconds']:.1f} "
                 f"| {o['train_overhead_vs_resid']*100:+.1f}% | {o['eval_overhead_vs_resid']*100:+.1f}% |")
    L += ["", "## 稳定性发现（核心）", "",
          "- 768维表征级 FiLM 在 head 不裁剪主协议下 5/5 发散；latent 64维瓶颈 5/5 稳定 → 位置选择首先是稳定性问题。", "",
          "## cc 参考臂（head-concat + head_clip=true，混杂口径，不入检验族；本地源json独立复核）", "",
          "| seed | paper5_full | auc_late | head_clip |", "|---|---|---|---|"]
    for s in seeds:
        r = g4["cc_reference_headconcat_headclip_true"][str(s)]
        L.append(f"| {s} | {r['paper5_full']:.4f} | {r['auc_late']:.4f} | {r['head_clip']} |")
    L += ["", "> input-concat：工况拼接输入通道14→18（窗内恒定、通道无关接口），重构目标仍14传感通道；",
          "> output-residual：作用于标准化输出空间（非反标准化量测）；各臂工况覆盖相同、无未来信息。", "",
          "## 发散记录（预注册：不静默删除）", ""]
    for t, f in sorted(g4["failures"].items()):
        L.append(f"- {t}: ep{f['diverged_epoch']} 发散, final_loss={f['final_loss']}")
    open(os.path.join(HERE, "g4_position_table.md"), "w", encoding="utf-8", newline="").write("\n".join(L))

    # ---- 跨组总览
    L = ["# G1–G4 全臂总览（t10 独立复算；主指标 paper5_full@max_P99，restoreIN 仅 auc_late@max）", "",
         "| 组 | 臂 | 指标 | 来源 | n | mean | std(ddof1) | std(ddof0) | 备注 |",
         "|---|---|---|---|---|---|---|---|---|"]
    src = {"full": "E3 D_film复用(npz复算)", "latent": "E3 D_film复用(npz复算)", "main": "E3 D_film复用(npz复算)",
           "no": "E3 A_none复用+BS64补跑", "restoreIN": "v3归档(仅auc_late)"}
    for k, grp in [("g1", "G1"), ("g2", "G2"), ("g3", "G3"), ("g4", "G4")]:
        for a, st in S[k]["arms"].items():
            if a == "no_bs8_sensitivity":
                continue
            if a == "restoreIN":
                p = st["auc_late"]; metric = "auc_late"; remark = "仅auc_late（缺PR-AUC无npz）"
            else:
                p = st["paper5_full"]; metric = "paper5_full"
                remark = "发散降级描述性" if S[k]["descriptive_only_arms"].get(a) else ""
            source = src.get(a, "新run(发散,FAILED记录)" if S[k]["diverged_count"].get(a, 0) >= 2 else "新run(npz复算)")
            L.append(f"| {grp} | {a} | {metric} | {source} | {p['n_available']} "
                     f"| {fmt(p['mean'])} | {fmt(p['std_sample_ddof1'])} | {fmt(p['std_pop_ddof0'])} | {remark} |")
    L += ["", "## 检验族结论速览（族内Holm，α=0.05）", "",
          "| 族 | 比较 | n | Δ均值 | p_Holm | 显著 |", "|---|---|---|---|---|---|"]
    for k in ("g1", "g2", "g3", "g4"):
        for fam, tests in S[k]["tests"].items():
            if "sensitivity" in fam:
                continue
            for c in tests:
                sig = "是" if c.get("significant_holm_0.05") else ("否" if c.get("significant_holm_0.05") is False else "—(n=0描述性)")
                L.append(f"| {fam} | {c['a']} vs {c['b']} | {c['n']} | {fmt(c['mean_diff'],'+.4f')} | {fmt(c['p_holm'],'.4g')} | {sig} |")
    L += ["", "> 口径：std一律样本std(ddof1)并附ddof0；历史归档±为ddof0（restoreIN 0.8627±0.0062、full 0.9221±0.0083）。",
          "> 差值由未舍入值计算；发散种子listwise剔除并显式报告n；图表只由本目录 recomputed summary 生成。"]
    open(os.path.join(HERE, "t10_all_groups_overview.md"), "w", encoding="utf-8", newline="").write("\n".join(L))

if __name__ == "__main__":
    sys.exit(main())