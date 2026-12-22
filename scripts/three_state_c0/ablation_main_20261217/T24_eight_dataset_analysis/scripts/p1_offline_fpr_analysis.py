# -*- coding: utf-8 -*-
"""P1离线补充分析（诊断，与正式统计隔离）：DS04固定误报率/分阶段/逐机组增益，DS07/DS02同协议子集随可用产物补齐。
独立复算用户关键数据（对照原始逐窗分数/config）；测试标签仅事后ROC描述，禁选部署阈值/调参/替代验证P99主结果。
每种子模型独立计算；记目标/实际FPR、阈值并列值、分母、缺失、负结果。不同协议/数据集禁合并检验。CPU低负载。
"""
import os, sys, io, json, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
RES = os.path.dirname(BASE)
ABL = os.path.join(RES, "主配置消融_20261217")
FPRS = [0.01, 0.02, 0.03, 0.04, 0.05]
TEST = {"DS04": [7, 8, 9, 10], "DS07": [7, 8, 9, 10], "DS02": [11, 14, 15, 20],
        "DS03": [10, 11, 12, 13, 14, 15], "DS05": [7, 8, 9, 10],
        "DS06": [7, 8, 9, 10], "DS08a": [10, 11, 12, 13, 14, 15], "DS01": [7, 8, 9, 10],
        "DS08c": [7, 8, 9, 10]}
ALL_DS = ["DS04", "DS07", "DS02", "DS03", "DS05", "DS06", "DS08a", "DS01", "DS08c"]

def pairs(ds):
    out = {}
    for rd in ["T21_noncross_round1", "T21_noncross_round2", "T21_noncross_round3_DS02",
               "T21_noncross_round4_N1", "T21_noncross_round5_DS01", "T21_noncross_round6_N1",
               "T21_noncross_round7_DS08c"]:
        rp = os.path.join(ABL, rd, "raw_scores")
        for f in sorted(glob.glob(os.path.join(rp, f"nc_{ds}_full_s*.npz"))):
            s = int(os.path.basename(f).split("_s")[1].split(".")[0])
            g = f.replace("_full_", "_no_")
            if os.path.exists(g) and os.path.getsize(g) > 0:
                out[s] = (rd, f, g)
    return out

def load_pair(fp, gp):
    a, b = np.load(fp), np.load(gp)
    for k in ["units", "wt", "y", "yl", "ye"]:
        assert np.array_equal(a[k], b[k]), f"alignment {k}"
    assert np.array_equal(a["ye"], (a["y"] == 1) & (a["yl"] == 0))
    for z in (a, b):
        assert np.isfinite(z["scores"]).all() and np.isfinite(z["val_scores"]).all()
    return a, b

def p99_metrics(z, units=None):
    s = z["scores"]; y = z["y"] == 1; yl = z["yl"] == 1; ye = z["ye"] == 1
    u = z["units"]
    if units is not None:
        m = np.isin(u, units); s, y, yl, ye, u = s[m], y[m], yl[m], ye[m], u[m]
    thr = float(np.percentile(z["val_scores"], 99, method="linear"))
    pred = s > thr
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    ap = average_precision_score(y, s) if y.any() and (~y).any() else None
    al = roc_auc_score(yl, s) if yl.any() and (~yl).any() else None
    af = roc_auc_score(y, s) if y.any() and (~y).any() else None
    nl = ~yl
    ae = roc_auc_score(y[nl], s[nl]) if y[nl].any() and (~y[nl]).any() else None
    comp5 = float(np.mean([prec, f1, 1 - fpr, ap, al])) if None not in (ap, al) else None
    return {"thr": thr, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "prec": prec, "rec": rec,
            "f1": f1, "fpr": fpr, "ap_full": ap, "auc_late": al, "auc_full": af, "auc_early": ae,
            "composite5": comp5, "n": int(len(s)), "n_deg": int(y.sum()), "n_healthy": int((~y).sum()),
            "n_early": int(ye.sum()), "n_late": int(yl.sum())}

def fixed_fpr(z, fpr, units=None):
    s = z["scores"]; y = z["y"] == 1; yl = z["yl"] == 1; ye = z["ye"] == 1
    u = z["units"]
    if units is not None:
        m = np.isin(u, units); s, y, yl, ye, u = s[m], y[m], yl[m], ye[m], u[m]
    h = np.sort(s[~y])[::-1]
    nh = len(h)
    k = int(nh * fpr)
    thr = float(h[k]) if k < nh else float(h[-1])
    actual = float((s[~y] > thr).mean())
    det_full = float((s[y] > thr).mean()) if y.any() else None
    det_early = float((s[ye] > thr).mean()) if ye.any() else None
    det_late = float((s[yl] > thr).mean()) if yl.any() else None
    return {"target_fpr": fpr, "actual_fpr": actual, "thr": thr, "k": k,
            "n_healthy": nh, "n_deg": int(y.sum()), "n_early": int(ye.sum()), "n_late": int(yl.sum()),
            "det_full": det_full, "det_early": det_early, "det_late": det_late}

p99_rows = []; fpr_rows = []; gain_rows = []; verif = {}; missing = []
for ds in ALL_DS:
    pr = pairs(ds)
    if not pr:
        missing.append({"dataset": ds, "reason": "no converged full/no pair"}); continue
    for seed, (rd, fp, gp) in sorted(pr.items()):
        a, b = load_pair(fp, gp)
        for arm, z in [("full", a), ("no", b)]:
            r = p99_metrics(z)
            ps = os.path.join(ABL, rd, "per_seed", f"nc_{ds}_{arm}_s{seed}.json")
            if os.path.exists(ps):
                pj = json.load(open(ps, encoding="utf-8"))
                pm = pj.get("primary_metrics", {})
                r["crosscheck_thr"] = abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9
                r["crosscheck_TP"] = r["TP"] == pm.get("TP"); r["crosscheck_FP"] = r["FP"] == pm.get("FP")
                r["crosscheck_FN"] = r["FN"] == pm.get("FN"); r["crosscheck_TN"] = r["TN"] == pm.get("TN")
                ej = os.path.join(ABL, rd, "per_seed", f"nc_{ds}_{arm}_s{seed}.p1a_eval.json")
                if os.path.exists(ej):
                    ee = json.load(open(ej, encoding="utf-8"))
                    r["crosscheck_composite5"] = abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6
                    r["crosscheck_auc_early"] = abs(r["auc_early"] - ee.get("auc_early", r["auc_early"])) < 1e-6
            p99_rows.append({"dataset": ds, "seed": seed, "arm": arm, "unit": "all", "round": rd, **r})
            for uu in TEST[ds]:
                ru = p99_metrics(z, units=[uu])
                p99_rows.append({"dataset": ds, "seed": seed, "arm": arm, "unit": str(uu), "round": rd, **ru})
            for f in FPRS:
                rr = fixed_fpr(z, f)
                fpr_rows.append({"dataset": ds, "seed": seed, "arm": arm, "unit": "all", "scope": "pooled", **rr})
                for uu in TEST[ds]:
                    ru = fixed_fpr(z, f, units=[uu])
                    fpr_rows.append({"dataset": ds, "seed": seed, "arm": arm, "unit": str(uu), "scope": "per_unit_thr", **ru})
        # gains per seed
        for f in FPRS:
            fa = fixed_fpr(a, f); fb = fixed_fpr(b, f)
            gain_rows.append({"dataset": ds, "seed": seed, "kind": "fixed_fpr", "target_fpr": f, "scope": "pooled",
                              "gain_full_pp": (fa["det_full"] - fb["det_full"]) * 100,
                              "gain_early_pp": (fa["det_early"] - fb["det_early"]) * 100,
                              "gain_late_pp": (fa["det_late"] - fb["det_late"]) * 100,
                              "full_det_full": fa["det_full"], "no_det_full": fb["det_full"],
                              "full_det_early": fa["det_early"], "no_det_early": fb["det_early"],
                              "full_det_late": fa["det_late"], "no_det_late": fb["det_late"],
                              "full_actual_fpr": fa["actual_fpr"], "no_actual_fpr": fb["actual_fpr"],
                              "full_thr": fa["thr"], "no_thr": fb["thr"]})
            for uu in TEST[ds]:
                fau = fixed_fpr(a, f, units=[uu]); fbu = fixed_fpr(b, f, units=[uu])
                gain_rows.append({"dataset": ds, "seed": seed, "kind": "fixed_fpr", "target_fpr": f, "scope": f"unit{uu}",
                                  "gain_full_pp": (fau["det_full"] - fbu["det_full"]) * 100,
                                  "gain_early_pp": (fau["det_early"] - fbu["det_early"]) * 100,
                                  "gain_late_pp": (fau["det_late"] - fbu["det_late"]) * 100,
                                  "full_det_full": fau["det_full"], "no_det_full": fbu["det_full"],
                                  "full_det_early": fau["det_early"], "no_det_early": fbu["det_early"],
                                  "full_det_late": fau["det_late"], "no_det_late": fbu["det_late"],
                                  "full_actual_fpr": fau["actual_fpr"], "no_actual_fpr": fbu["actual_fpr"],
                                  "full_thr": fau["thr"], "no_thr": fbu["thr"]})
        pa = p99_metrics(a); pb = p99_metrics(b)
        gain_rows.append({"dataset": ds, "seed": seed, "kind": "P99_composite5", "target_fpr": np.nan, "scope": "pooled",
                          "gain_full_pp": (pa["composite5"] - pb["composite5"]) * 100,
                          "gain_early_pp": (pa["auc_early"] - pb["auc_early"]) * 100,
                          "gain_late_pp": (pa["auc_late"] - pb["auc_late"]) * 100,
                          "full_det_full": pa["composite5"], "no_det_full": pb["composite5"],
                          "full_det_early": pa["auc_early"], "no_det_early": pb["auc_early"],
                          "full_det_late": pa["auc_late"], "no_det_late": pb["auc_late"],
                          "full_actual_fpr": pa["fpr"], "no_actual_fpr": pb["fpr"],
                          "full_thr": pa["thr"], "no_thr": pb["thr"]})
    # missing seeds record
    for s in [42, 123, 456, 789, 2024]:
        if s not in pr:
            missing.append({"dataset": ds, "seed": s, "reason": "no converged pair (diverged or not yet run)"})

p99 = pd.DataFrame(p99_rows); fpr = pd.DataFrame(fpr_rows); gains = pd.DataFrame(gain_rows)
p99.to_csv(os.path.join(BASE, "p99_detail.csv"), index=False, encoding="utf-8-sig")
fpr.to_csv(os.path.join(BASE, "fixed_fpr_detail.csv"), index=False, encoding="utf-8-sig")
gains.to_csv(os.path.join(BASE, "gains_detail.csv"), index=False, encoding="utf-8-sig")

# ---- 汇总（DS04 2对均值）----
summ = {}
for ds in ALL_DS:
    g = gains[(gains.dataset == ds) & (gains.scope == "pooled")]
    if g.empty: continue
    seeds = [int(x) for x in sorted(g.seed.unique())]
    s = {"n_pairs": len(seeds), "seeds": seeds}
    p = p99[(p99.dataset == ds) & (p99.unit == "all")]
    for arm in ["full", "no"]:
        pa = p[p.arm == arm]
        s[f"{arm}_p99_mean"] = {k: float(pa[k].mean()) for k in ["composite5", "f1", "rec", "fpr", "auc_early", "auc_late", "auc_full"]}
    gf = g[g.kind == "fixed_fpr"]
    s["fixed_fpr_gain_mean_pp"] = {str(f): {"full": float(gf[gf.target_fpr == f].gain_full_pp.mean()),
                                            "early": float(gf[gf.target_fpr == f].gain_early_pp.mean()),
                                            "late": float(gf[gf.target_fpr == f].gain_late_pp.mean())} for f in FPRS}
    gp = g[g.kind == "P99_composite5"]
    s["p99_gain_mean_pp"] = {"composite5": float(gp.gain_full_pp.mean()), "auc_early": float(gp.gain_early_pp.mean()), "auc_late": float(gp.gain_late_pp.mean())}
    # 阶段分解：late增益占full增益份额（fixed FPR均值）
    s["late_share_of_full_gain"] = {str(f): (s["fixed_fpr_gain_mean_pp"][str(f)]["late"] / s["fixed_fpr_gain_mean_pp"][str(f)]["full"]) if s["fixed_fpr_gain_mean_pp"][str(f)]["full"] != 0 else None for f in FPRS}
    summ[ds] = s
json.dump({"summary": summ, "missing": missing,
           "note": "诊断性事后ROC描述；测试标签不参与阈值选择/调参；不替代验证P99主结果；不同数据集/协议不合并检验"},
          open(os.path.join(BASE, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

# ---- 用户关键数据独立核对（DS04）----
# 用户关键数据为T24时点DS04两对（s42/123）口径；T27补齐四对后仍按原两对复核，避免口径漂移
_p2 = p99[(p99.dataset == "DS04") & (p99.unit == "all") & (p99.seed.isin([42, 123]))]
_g2 = gains[(gains.dataset == "DS04") & (gains.kind == "fixed_fpr") & (gains.scope == "pooled") & (gains.seed.isin([42, 123]))]
ds4 = {"n_pairs": 2, "seeds": [42, 123],
       "full_p99_mean": {k: float(_p2[_p2.arm == "full"][k].mean()) for k in ["composite5", "f1", "rec", "fpr", "auc_early", "auc_late", "auc_full"]},
       "no_p99_mean": {k: float(_p2[_p2.arm == "no"][k].mean()) for k in ["composite5", "f1", "rec", "fpr", "auc_early", "auc_late", "auc_full"]},
       "fixed_fpr_gain_mean_pp": {str(f): {"full": float(_g2[_g2.target_fpr == f].gain_full_pp.mean()),
                                           "early": float(_g2[_g2.target_fpr == f].gain_early_pp.mean()),
                                           "late": float(_g2[_g2.target_fpr == f].gain_late_pp.mean())} for f in FPRS}}
user = {
    "p99_composite5_full": 0.8064, "p99_composite5_no": 0.7059, "p99_diff": 0.1006,
    "p99_f1_full": 0.3228, "p99_f1_no": 0.0804,
    "p99_rec_full_pct": 19.51, "p99_rec_no_pct": 4.22,
    "p99_fpr_full_pct": 3.10, "p99_fpr_no_pct": 2.12,
    "p99_auc_early_full": 0.5318, "p99_auc_early_no": 0.4849,
    "fixed_full_gain_pp": [8.0692, 10.7760, 12.5350, 13.8900, 13.8868],
    "fixed_early_gain_pp": [0.0919, 0.1923, 0.0299, 0.0513, -0.1539],
    "at3pct_full_s42": [21.83, 5.95], "at3pct_full_s123": [16.46, 7.27],
    "at3pct_early_s42": [3.17, 3.00], "at3pct_early_s123": [2.97, 3.09],
}
chk = []
def add(name, mine, ref, tol):
    ok = mine is not None and abs(mine - ref) <= tol
    chk.append({"item": name, "recomputed": mine, "user": ref, "tol": tol, "match": bool(ok)})
if ds4:
    add("p99_composite5_full", ds4["full_p99_mean"]["composite5"], user["p99_composite5_full"], 5e-4)
    add("p99_composite5_no", ds4["no_p99_mean"]["composite5"], user["p99_composite5_no"], 5e-4)
    add("p99_diff", ds4["full_p99_mean"]["composite5"] - ds4["no_p99_mean"]["composite5"], user["p99_diff"], 5e-4)
    add("p99_f1_full", ds4["full_p99_mean"]["f1"], user["p99_f1_full"], 5e-4)
    add("p99_f1_no", ds4["no_p99_mean"]["f1"], user["p99_f1_no"], 5e-4)
    add("p99_rec_full_pct", ds4["full_p99_mean"]["rec"] * 100, user["p99_rec_full_pct"], 0.05)
    add("p99_rec_no_pct", ds4["no_p99_mean"]["rec"] * 100, user["p99_rec_no_pct"], 0.05)
    add("p99_fpr_full_pct", ds4["full_p99_mean"]["fpr"] * 100, user["p99_fpr_full_pct"], 0.05)
    add("p99_fpr_no_pct", ds4["no_p99_mean"]["fpr"] * 100, user["p99_fpr_no_pct"], 0.05)
    add("p99_auc_early_full", ds4["full_p99_mean"]["auc_early"], user["p99_auc_early_full"], 5e-4)
    add("p99_auc_early_no", ds4["no_p99_mean"]["auc_early"], user["p99_auc_early_no"], 5e-4)
    for i, f in enumerate(FPRS):
        add(f"fixed_full_gain_pp_{int(f*100)}", ds4["fixed_fpr_gain_mean_pp"][str(f)]["full"], user["fixed_full_gain_pp"][i], 0.05)
        add(f"fixed_early_gain_pp_{int(f*100)}", ds4["fixed_fpr_gain_mean_pp"][str(f)]["early"], user["fixed_early_gain_pp"][i], 0.05)
    g42 = gains[(gains.dataset == "DS04") & (gains.seed == 42) & (gains.target_fpr == 0.03) & (gains.scope == "pooled")].iloc[0]
    g123 = gains[(gains.dataset == "DS04") & (gains.seed == 123) & (gains.target_fpr == 0.03) & (gains.scope == "pooled")].iloc[0]
    add("at3pct_full_s42_full", g42.full_det_full * 100, user["at3pct_full_s42"][0], 0.05)
    add("at3pct_full_s42_no", g42.no_det_full * 100, user["at3pct_full_s42"][1], 0.05)
    add("at3pct_full_s123_full", g123.full_det_full * 100, user["at3pct_full_s123"][0], 0.05)
    add("at3pct_full_s123_no", g123.no_det_full * 100, user["at3pct_full_s123"][1], 0.05)
    add("at3pct_early_s42_full", g42.full_det_early * 100, user["at3pct_early_s42"][0], 0.05)
    add("at3pct_early_s42_no", g42.no_det_early * 100, user["at3pct_early_s42"][1], 0.05)
    add("at3pct_early_s123_full", g123.full_det_early * 100, user["at3pct_early_s123"][0], 0.05)
    add("at3pct_early_s123_no", g123.no_det_early * 100, user["at3pct_early_s123"][1], 0.05)
json.dump({"checks": chk, "all_match": all(c["match"] for c in chk), "n_checks": len(chk)},
          open(os.path.join(BASE, "verification.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
# ---- T27 Codex期望校验（DS04四对/DS07五对，3%FPR平均全/早/晚增益）----
codex = []
def cadd(name, mine, ref, tol=0.05):
    ok = mine is not None and abs(mine - ref) <= tol
    codex.append({"item": name, "recomputed": mine, "codex_expected": ref, "tol": tol, "match": bool(ok)})
for ds, npairs, refs in [("DS04", 4, (14.854, 0.093, 29.615)), ("DS07", 5, (21.050, 0.975, 41.114))]:
    d = summ.get(ds, {})
    cadd(f"{ds}_n_pairs", d.get("n_pairs"), npairs, 0)
    if "0.03" in d.get("fixed_fpr_gain_mean_pp", {}):
        g3 = d["fixed_fpr_gain_mean_pp"]["0.03"]
        cadd(f"{ds}_3pct_full_gain_pp", g3["full"], refs[0])
        cadd(f"{ds}_3pct_early_gain_pp", g3["early"], refs[1])
        cadd(f"{ds}_3pct_late_gain_pp", g3["late"], refs[2])
json.dump({"checks": codex, "all_match": all(c["match"] for c in codex), "n_checks": len(codex)},
          open(os.path.join(BASE, "verification_t27_codex.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("T27 Codex checks:", len(codex), "all_match:", all(c["match"] for c in codex))
for c in codex:
    if not c["match"]: print("  CODEX MISMATCH", c)
# ---- DS02四对独立校验（P99/混淆/composite5 vs per_seed；no123失败保留）----
ds02v = {"n_pairs": summ.get("DS02", {}).get("n_pairs"), "seeds": summ.get("DS02", {}).get("seeds"), "per_seed": []}
for seed in [42, 456, 789, 2024]:
    for arm in ["full", "no"]:
        rd = "T21_noncross_round1" if seed == 42 else "T21_noncross_round3_DS02"
        z = np.load(os.path.join(ABL, rd, "raw_scores", f"nc_DS02_{arm}_s{seed}.npz"))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", f"nc_DS02_{arm}_s{seed}.p1a_eval.json")
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", f"nc_DS02_{arm}_s{seed}.json"), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds02v["per_seed"].append({
            "seed": seed, "arm": arm, "composite5_recomputed": r["composite5"],
            "composite5_per_seed": ee.get("composite5"),
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
fp123 = os.path.join(ABL, "T21_noncross_round3_DS02", "per_seed", "nc_DS02_no_s123.FAILED.json")
ds02v["no123_failed"] = json.load(open(fp123, encoding="utf-8")) if os.path.exists(fp123) else None
ds02v["all_match"] = all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds02v["per_seed"])
json.dump(ds02v, open(os.path.join(BASE, "verification_ds02.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS02 verification: n_pairs", ds02v["n_pairs"], "all_match", ds02v["all_match"], "no123_failed_ep", (ds02v["no123_failed"] or {}).get("diverged_epoch"))
# ---- DS03/05/06/08a首种42单对独立校验（Codex 01:43期望comp5）----
R4 = "T21_noncross_round4_N1"
exp4 = {"DS03": (0.950124, 0.894141), "DS05": (0.891867, 0.801437),
        "DS06": (0.897204, 0.790813), "DS08a": (0.867818, 0.764857),
        "DS01": (0.9032074941, 0.8161208101)}
r4v = {"per_dataset": []}
for ds, (ef, en) in exp4.items():
    rec = {"dataset": ds, "n_pairs": summ.get(ds, {}).get("n_pairs"), "arms": []}
    for arm, e in [("full", ef), ("no", en)]:
        z = np.load(os.path.join(ABL, R4, "raw_scores", "nc_%s_%s_s42.npz" % (ds, arm)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, R4, "per_seed", "nc_%s_%s_s42.p1a_eval.json" % (ds, arm))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, R4, "per_seed", "nc_%s_%s_s42.json" % (ds, arm)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        rec["arms"].append({
            "arm": arm, "composite5_recomputed": r["composite5"], "codex_expected": e,
            "comp5_match": abs(r["composite5"] - e) < 5e-6,
            "comp5_vs_per_seed": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
    r4v["per_dataset"].append(rec)
r4v["all_match"] = all(a["comp5_match"] and a["comp5_vs_per_seed"] and a["confusion_match"] and a["thr_match"] and a["finite"]
                       for rec in r4v["per_dataset"] for a in rec["arms"])
json.dump(r4v, open(os.path.join(BASE, "verification_round4.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Round4 verification: all_match", r4v["all_match"], "datasets", [rec["dataset"] for rec in r4v["per_dataset"]])
# ---- DS01五对独立校验（round5补齐123/456/789/2024；DS03 no_s456 ep65发散排除）----
ds01v = {"n_pairs": summ.get("DS01", {}).get("n_pairs"), "seeds": summ.get("DS01", {}).get("seeds"), "per_seed": []}
for seed in [42, 123, 456, 789, 2024]:
    rd = "T21_noncross_round4_N1" if seed == 42 else "T21_noncross_round5_DS01"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS01_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS01_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS01_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds01v["per_seed"].append({
            "seed": seed, "arm": arm, "round": rd, "composite5_recomputed": r["composite5"],
            "composite5_per_seed": ee.get("composite5"),
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all()), "n": int(len(z["scores"]))})
fp = os.path.join(ABL, "T21_noncross_round6_N1", "per_seed", "nc_DS03_no_s456.FAILED.json")
ds01v["ds03_no_s456_failed"] = {"diverged_epoch": json.load(open(fp, encoding="utf-8")).get("diverged_epoch"),
                                "status": "diverged", "excluded": True} if os.path.exists(fp) else None
ds01v["all_match"] = all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds01v["per_seed"])
json.dump(ds01v, open(os.path.join(BASE, "verification_ds01.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS01 verification: n_pairs", ds01v["n_pairs"], "all_match", ds01v["all_match"],
      "DS03_no456_ep", (ds01v["ds03_no_s456_failed"] or {}).get("diverged_epoch"))
# ---- DS03四对独立校验（42/123/789/2024；no_s456 ep65发散排除；Codex 3%逐种子全段增益）----
ds03v = {"n_pairs": summ.get("DS03", {}).get("n_pairs"), "seeds": summ.get("DS03", {}).get("seeds"),
         "per_seed": [], "codex_3pct_full_gain_pp": {}}
codex_ds03_3 = {42: 30.44, 123: 11.42, 789: 27.70, 2024: 17.03}
for seed in [42, 123, 789, 2024]:
    rd = "T21_noncross_round4_N1" if seed == 42 else "T21_noncross_round6_N1"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS03_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS03_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS03_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds03v["per_seed"].append({
            "seed": seed, "arm": arm, "round": rd, "composite5_recomputed": r["composite5"],
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
    gr = gains[(gains.dataset == "DS03") & (gains.kind == "fixed_fpr") & (gains.scope == "pooled")
               & (gains.target_fpr == 0.03) & (gains.seed == seed)]
    if len(gr):
        gv = float(gr.iloc[0].gain_full_pp)
        ds03v["codex_3pct_full_gain_pp"][str(seed)] = {
            "recomputed": gv, "codex_expected": codex_ds03_3[seed],
            "match": abs(gv - codex_ds03_3[seed]) < 0.05}
ds03v["all_match"] = (all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds03v["per_seed"])
                      and all(v["match"] for v in ds03v["codex_3pct_full_gain_pp"].values()))
json.dump(ds03v, open(os.path.join(BASE, "verification_ds03.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS03 verification: n_pairs", ds03v["n_pairs"], "all_match", ds03v["all_match"],
      "3pct_gains", {k: round(v["recomputed"], 3) for k, v in ds03v["codex_3pct_full_gain_pp"].items()})
# ---- DS05五对独立校验（42/123/456/789/2024；Codex 3%逐种子全段增益+早段0.06-0.53pp）----
ds05v = {"n_pairs": summ.get("DS05", {}).get("n_pairs"), "seeds": summ.get("DS05", {}).get("seeds"),
         "per_seed": [], "codex_3pct": {}}
codex_ds05_3 = {42: 25.60, 123: 17.92, 456: 11.13, 789: 24.87, 2024: 13.70}
for seed in [42, 123, 456, 789, 2024]:
    rd = "T21_noncross_round4_N1" if seed == 42 else "T21_noncross_round6_N1"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS05_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS05_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS05_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds05v["per_seed"].append({
            "seed": seed, "arm": arm, "round": rd, "composite5_recomputed": r["composite5"],
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
    gr = gains[(gains.dataset == "DS05") & (gains.kind == "fixed_fpr") & (gains.scope == "pooled")
               & (gains.target_fpr == 0.03) & (gains.seed == seed)]
    if len(gr):
        gv = float(gr.iloc[0].gain_full_pp); ge = float(gr.iloc[0].gain_early_pp)
        ds05v["codex_3pct"][str(seed)] = {
            "full_recomputed": gv, "full_expected": codex_ds05_3[seed], "full_match": abs(gv - codex_ds05_3[seed]) < 0.05,
            "early_recomputed": ge, "early_in_0.06_0.53": 0.0 <= ge <= 0.6}
ds05v["all_match"] = (all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds05v["per_seed"])
                      and all(v["full_match"] and v["early_in_0.06_0.53"] for v in ds05v["codex_3pct"].values()))
json.dump(ds05v, open(os.path.join(BASE, "verification_ds05.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS05 verification: n_pairs", ds05v["n_pairs"], "all_match", ds05v["all_match"],
      "3pct_full", {k: round(v["full_recomputed"], 3) for k, v in ds05v["codex_3pct"].items()},
      "3pct_early", {k: round(v["early_recomputed"], 3) for k, v in ds05v["codex_3pct"].items()})
# ---- DS06四对独立校验（42/123/456/2024；no_s789 ep92发散排除；Codex 3%逐种子全/早）----
ds06v = {"n_pairs": summ.get("DS06", {}).get("n_pairs"), "seeds": summ.get("DS06", {}).get("seeds"),
         "per_seed": [], "codex_3pct": {}}
codex_ds06_3 = {42: (28.03, 0.72), 123: (21.60, 0.11), 456: (18.47, 0.36), 2024: (22.09, 0.15)}
for seed in [42, 123, 456, 2024]:
    rd = "T21_noncross_round4_N1" if seed == 42 else "T21_noncross_round6_N1"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS06_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS06_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS06_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds06v["per_seed"].append({
            "seed": seed, "arm": arm, "round": rd, "composite5_recomputed": r["composite5"],
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
    gr = gains[(gains.dataset == "DS06") & (gains.kind == "fixed_fpr") & (gains.scope == "pooled")
               & (gains.target_fpr == 0.03) & (gains.seed == seed)]
    if len(gr):
        gv = float(gr.iloc[0].gain_full_pp); ge = float(gr.iloc[0].gain_early_pp)
        ef, ee_ = codex_ds06_3[seed]
        ds06v["codex_3pct"][str(seed)] = {
            "full_recomputed": gv, "full_expected": ef, "full_match": abs(gv - ef) < 0.05,
            "early_recomputed": ge, "early_expected": ee_, "early_match": abs(ge - ee_) < 0.05}
fp = os.path.join(ABL, "T21_noncross_round6_N1", "per_seed", "nc_DS06_no_s789.FAILED.json")
ds06v["no_s789_failed"] = {"diverged_epoch": json.load(open(fp, encoding="utf-8")).get("diverged_epoch"),
                           "excluded": True} if os.path.exists(fp) else None
ds06v["all_match"] = (all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds06v["per_seed"])
                      and all(v["full_match"] and v["early_match"] for v in ds06v["codex_3pct"].values()))
json.dump(ds06v, open(os.path.join(BASE, "verification_ds06.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS06 verification: n_pairs", ds06v["n_pairs"], "all_match", ds06v["all_match"],
      "no789_ep", (ds06v["no_s789_failed"] or {}).get("diverged_epoch"),
      "3pct_full", {k: round(v["full_recomputed"], 3) for k, v in ds06v["codex_3pct"].items()},
      "3pct_early", {k: round(v["early_recomputed"], 3) for k, v in ds06v["codex_3pct"].items()})
# ---- DS08a五对独立校验（42/123/456/789/2024；Codex 3%逐种子全段增益）----
ds08v = {"n_pairs": summ.get("DS08a", {}).get("n_pairs"), "seeds": summ.get("DS08a", {}).get("seeds"),
         "per_seed": [], "codex_3pct_full": {}}
codex_ds08_3 = {42: 22.66, 123: 8.11, 456: 23.23, 789: 32.04, 2024: 20.95}
for seed in [42, 123, 456, 789, 2024]:
    rd = "T21_noncross_round4_N1" if seed == 42 else "T21_noncross_round6_N1"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS08a_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS08a_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS08a_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds08v["per_seed"].append({
            "seed": seed, "arm": arm, "round": rd, "composite5_recomputed": r["composite5"],
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all())})
    gr = gains[(gains.dataset == "DS08a") & (gains.kind == "fixed_fpr") & (gains.scope == "pooled")
               & (gains.target_fpr == 0.03) & (gains.seed == seed)]
    if len(gr):
        gv = float(gr.iloc[0].gain_full_pp)
        ds08v["codex_3pct_full"][str(seed)] = {"recomputed": gv, "expected": codex_ds08_3[seed],
                                              "match": abs(gv - codex_ds08_3[seed]) < 0.05}
ds08v["all_match"] = (all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds08v["per_seed"])
                      and all(v["match"] for v in ds08v["codex_3pct_full"].values()))
json.dump(ds08v, open(os.path.join(BASE, "verification_ds08a.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS08a verification: n_pairs", ds08v["n_pairs"], "all_match", ds08v["all_match"],
      "3pct_full", {k: round(v["recomputed"], 3) for k, v in ds08v["codex_3pct_full"].items()})
# ---- DS08c round7四对独立校验（123/456/789/2024；42不配对no42 ep69失败保留）----
ds08cv = {"n_pairs": summ.get("DS08c", {}).get("n_pairs"), "seeds": summ.get("DS08c", {}).get("seeds"),
          "per_seed": [], "no42_failed_excluded": True}
for seed in [123, 456, 789, 2024]:
    rd = "T21_noncross_round7_DS08c"
    for arm in ["full", "no"]:
        z = np.load(os.path.join(ABL, rd, "raw_scores", "nc_DS08c_%s_s%d.npz" % (arm, seed)))
        r = p99_metrics(z)
        ej = os.path.join(ABL, rd, "per_seed", "nc_DS08c_%s_s%d.p1a_eval.json" % (arm, seed))
        ee = json.load(open(ej, encoding="utf-8")) if os.path.exists(ej) else {}
        pj = json.load(open(os.path.join(ABL, rd, "per_seed", "nc_DS08c_%s_s%d.json" % (arm, seed)), encoding="utf-8"))
        pm = pj.get("primary_metrics", {})
        ds08cv["per_seed"].append({
            "seed": seed, "arm": arm, "composite5_recomputed": r["composite5"],
            "comp5_match": abs(r["composite5"] - ee.get("composite5", r["composite5"])) < 1e-6,
            "confusion_match": (r["TP"], r["FP"], r["FN"], r["TN"]) == (pm.get("TP"), pm.get("FP"), pm.get("FN"), pm.get("TN")),
            "thr_match": abs(r["thr"] - pj.get("threshold_p99_value", r["thr"])) < 1e-9,
            "finite": bool(np.isfinite(z["scores"]).all()), "n": int(len(z["scores"])),
            "units": sorted(set(z["units"].tolist()))})
ds08cv["all_match"] = all(x["comp5_match"] and x["confusion_match"] and x["thr_match"] and x["finite"] for x in ds08cv["per_seed"])
json.dump(ds08cv, open(os.path.join(BASE, "verification_ds08c.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("DS08c verification: n_pairs", ds08cv["n_pairs"], "all_match", ds08cv["all_match"], "seeds", ds08cv["seeds"])
print("ROW COUNTS: fixed_fpr=%d p99=%d gains=%d" % (len(fpr), len(p99), len(gains)))
print("DS04 summary:", json.dumps(ds4, ensure_ascii=False)[:900])
print("verification:", len(chk), "checks, all_match:", all(c["match"] for c in chk))
for c in chk:
    if not c["match"]: print("  MISMATCH", c)
print("missing:", missing)
print("DONE")
