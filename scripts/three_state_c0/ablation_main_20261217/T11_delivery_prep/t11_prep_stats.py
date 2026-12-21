# -*- coding: utf-8 -*-
"""t11 交付准备（integrator，captain 2026-12-19 指令）：已完成组统计复算 + 机器可读结果。

范围（只纳入已通过验收的完成组）：G1-G4（t10）、P1-A（t13）、P1-B（t15）、P1-C（t9）。
T16 未完成（runner 进行中）→ 不纳入，见 pending_reasons.md。G5/G6 不在本批指令清单。

口径（关键）：
  - 论文权威口径 = P0-A 核定标签（v2）重评分：DS02_标签与基线复核_20261218/windows.csv + audit.py 方法。
    本脚本由 raw npz + windows.csv 独立复算 rescored.csv / paired.csv，并补 符号检验 + 95%CI。
  - 原标签（t10 复算件）仅作历史口径保留，显式标注 historical_original_label，不与核定口径混排。
  - P1-A/P1-B 的 npz 本身即 v2 标签 + strict-stats 协议；P1-C 复用 P1-A npz（v2）。
  - 统计单位=种子；配对 Holm 族内校正；发散 listwise 剔除显式报告 n；机组等权与合并窗口双口径。

输出（本目录）：
  corrected/   核定标签复算（权威）：corrected_arms.json / corrected_paired.json / corrected_per_seed.csv
  original_label/  G1-G4 原标签扩展（历史）：g{1..4}_stats_extended.json
  p1a/ p1b/ p1c/   各组复算与核验 JSON
  machine_readable/  results_long.csv / comparisons.csv / arms_summary.csv
  t11_prep_verification.json  全部核验与问题清单
"""
import json, os, sys, csv
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))                    # 主配置消融_20261217
RES = os.path.abspath(os.path.join(ROOT, ".."))                     # 实验结果
REVIEW = os.path.abspath(os.path.join(RES, "..", "04_实验结果汇总", "DS02_标签与基线复核_20261218"))
E3 = os.path.join(RES, "E3_工况处理四臂")
P1C = os.path.join(RES, "P1C_事件级评价与在线稳定性_20261219")
T10 = os.path.join(ROOT, "T10_stats_recompute")
SEEDS = [42, 123, 456, 789, 2024]
TEST = [11, 14, 15, 20]
ISSUES, NOTES = [], []

def issue(m): ISSUES.append(m); print("[ISSUE]", m)
def note(m): NOTES.append(m)
def jload(p):
    with open(p, encoding="utf-8-sig") as f: return json.load(f)
def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f: json.dump(o, f, ensure_ascii=False, indent=1)
def csvload(p):
    with open(p, encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
def close(a, b, atol=1e-8, rtol=1e-6):
    if a is None or b is None: return a is None and b is None
    return abs(a - b) <= atol + rtol * abs(b)
def holm(pv):
    m = len(pv); order = np.argsort(pv); adj = [0.0]*m; prev = 0.0
    for r, i in enumerate(order):
        prev = max(prev, (m-r)*pv[i]); adj[i] = min(1.0, prev)
    return adj
def sign_p(d):
    n = len(d); pos = int((np.asarray(d) > 0).sum())
    return float(stats.binomtest(pos, n, 0.5, alternative="two-sided").pvalue) if n else None
def ci95_diff(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2: return None
    se = d.std(ddof=1)/np.sqrt(n); tc = stats.t.ppf(0.975, n-1)
    return [float(d.mean()-tc*se), float(d.mean()+tc*se)]
def ci95_mean(v):
    v = np.asarray(v, float); n = len(v)
    if n < 2: return None
    se = v.std(ddof=1)/np.sqrt(n); tc = stats.t.ppf(0.975, n-1)
    return [float(v.mean()-tc*se), float(v.mean()+tc*se)]

# ================================================================ A. 核定标签复算（权威）
def calc(y, l, s, p):
    """与 audit.py calc 完全一致：score=(ap+al+f1+pr+1-fpr)/5 = paper5_full。"""
    y = np.asarray(y, bool); l = np.asarray(l, bool); p = np.asarray(p, bool)
    tp = int((p & y).sum()); fp = int((p & ~y).sum())
    pr = tp/max(1, tp+fp); rec = tp/y.sum() if y.sum() else None
    fpr = fp/(~y).sum() if (~y).sum() else None
    f1 = 2*tp/(p.sum()+y.sum()) if (p.sum()+y.sum()) else 0.0
    ap = float(average_precision_score(y, s)) if y.sum() else None
    al = float(roc_auc_score(l, s)) if len(np.unique(l)) > 1 else None
    af = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    ae = float(roc_auc_score(y[~l], s[~l])) if len(np.unique(y[~l])) > 1 else None
    score = (ap+al+f1+pr+1-fpr)/5 if None not in (ap, al, pr, fpr) else None
    return dict(full=af, early=ae, late=al, ap=ap, f1=float(f1), precision=float(pr),
                recall=float(rec) if rec is not None else None, fpr=float(fpr) if fpr is not None else None,
                score=score, TP=tp, FP=fp)

def corrected_recompute():
    win = csvload(os.path.join(REVIEW, "windows.csv"))
    te = [r for r in win if r["split"] == "test"]
    assert len(te) == 33692
    U = np.array([int(r["unit"]) for r in te]); WT = np.array([int(r["wt"]) for r in te])
    Y = np.array([int(r["y"]) for r in te], bool); L = np.array([int(r["late"]) for r in te], bool)
    O = np.array([int(r["old"]) for r in te], bool); OL = np.array([int(r["old_late"]) for r in te], bool)
    assert Y.sum() == 23257 and L.sum() == 11629, (Y.sum(), L.sum())
    groups = [("all", U > 0)] + [(str(u), U == u) for u in TEST]
    metrics = []
    def assess(arm, seed, s, p):
        for label, m in groups:
            metrics.append(dict(arm=arm, seed=seed, unit=label, **calc(Y[m], L[m], s[m], p[m])))
    # E3 full/no：工作点由 TP+FP 重建（>=），与 audit.py 同法
    for arm, tag in [("full", "D_film"), ("no", "A_none")]:
        for seed in SEEDS:
            if arm == "no" and seed == 456: continue
            x = np.load(os.path.join(E3, f"raw_scores_{tag}_seed{seed}.npz"))
            assert np.array_equal(np.concatenate([x[f"labels_{u}"] for u in TEST]), O)
            s = np.concatenate([x[f"scores_{u}"] for u in TEST])
            f = jload(os.path.join(E3, f"e3_{tag}_seed{seed}.json"))
            assert f["config"]["BS"] == 64
            a = f["all_scores"]["max_P99"]; n = a["TP"]+a["FP"]
            t = np.sort(s); assert t[-n-1] < t[-n]
            p = s >= t[-n]
            assert (p & O).sum() == a["TP"] and (p & ~O).sum() == a["FP"]
            assess(arm, seed, s, p)
    # G1-G4 新 run：阈值 percentile(val_scores,99)，严格 >
    import glob
    for fi in sorted(glob.glob(os.path.join(ROOT, "G[1-4]*", "raw_scores", "g*.npz"))):
        _, arm, seed = os.path.splitext(os.path.basename(fi))[0].split("_")
        x = np.load(fi)
        assert np.array_equal(x["units"], U) and np.array_equal(x["wt"], WT)
        assert np.array_equal(x["y"], O) and np.array_equal(x["yl"], OL)
        s = x["scores"]
        assess(arm, int(seed[1:]), s, s > np.percentile(x["val_scores"], 99))
    # 与 rescored.csv 逐行核对
    ref = {(r["arm"], int(r["seed"]), r["unit"]): r for r in csvload(os.path.join(REVIEW, "rescored.csv"))}
    assert len(ref) == len(metrics), (len(ref), len(metrics))
    maxdiff = 0.0; nchecked = 0
    for m in metrics:
        r = ref[(m["arm"], m["seed"], m["unit"])]
        for k in ("full", "early", "late", "ap", "f1", "precision", "recall", "fpr", "score"):
            a, b = m[k], float(r[k])
            if not close(a, b, 1e-9, 1e-7):
                issue(f"corrected {m['arm']} s{m['seed']} {m['unit']} {k}: {a} vs rescored {b}")
            maxdiff = max(maxdiff, abs(a-b)); nchecked += 1
        for k in ("TP", "FP"):
            if m[k] != int(r[k]): issue(f"corrected {m['arm']} s{m['seed']} {m['unit']} {k} mismatch")
    # 配对族（与 audit.py/paired.csv 同定义同方向）+ Holm + 符号 + CI
    dfm = {}
    for m in metrics:
        if m["unit"] == "all": dfm.setdefault(m["arm"], {})[m["seed"]] = m["score"]
    fams = {"F1": [("full", "scale"), ("full", "shift"), ("scale", "shift")],
            "F1aux": [("full", "no"), ("scale", "no"), ("shift", "no")],
            "F2": [("full", "det"), ("full", "sampnokl"), ("det", "sampnokl")],
            "F4": [("full", "concat"), ("full", "resid")]}
    pref = {(r["family"], r["A"], r["B"]): r for r in csvload(os.path.join(REVIEW, "paired.csv"))}
    tests = []
    for fam, pairs in fams.items():
        tmp = []
        for aa, bb in pairs:
            ss = [s for s in SEEDS if s in dfm.get(aa, {}) and s in dfm.get(bb, {})]
            d = np.array([dfm[aa][s]-dfm[bb][s] for s in ss])
            t, p = stats.ttest_rel([dfm[aa][s] for s in ss], [dfm[bb][s] for s in ss])
            rec = dict(family=fam, A=aa, B=bb, metric="paper5_full(composite5)", n=len(ss), seeds=ss,
                       per_seed_diff={str(s): float(v) for s, v in zip(ss, d)},
                       mean_diff=float(d.mean()), std_diff_ddof1=float(d.std(ddof=1)),
                       positive=int((d > 0).sum()), t=float(t), df=len(ss)-1, p_raw=float(p),
                       ci95=ci95_diff(d), sign_test_p=sign_p(d))
            r = pref[(fam, aa, bb)]
            for k, v in [("n", len(ss)), ("diff", rec["mean_diff"]), ("std", rec["std_diff_ddof1"]),
                         ("positive", rec["positive"]), ("p", rec["p_raw"])]:
                if not close(v, float(r[k]), 1e-9, 1e-6):
                    issue(f"paired {fam} {aa}-{bb} {k}: {v} vs {r[k]}")
            tmp.append(rec)
        for rec, adj in zip(tmp, holm([c["p_raw"] for c in tmp])):
            rec["p_holm"] = float(adj); rec["significant_holm_0.05"] = bool(adj < 0.05)
            r = pref[(fam, rec["A"], rec["B"])]
            if not close(adj, float(r["holm"]), 1e-9, 1e-6):
                issue(f"paired {fam} {rec['A']}-{rec['B']} holm: {adj} vs {r['holm']}")
        tests += tmp
    # 补充：核定标签下 G3 相关（restoreIN 无 npz 不可核定重评 → 仅 main vs perwin）
    supp = []
    for metric, key in [("auc_late", "late"), ("paper5_full", "score")]:
        aa, bb = "full", "perwin"
        ss = [s for s in SEEDS if s in dfm.get(aa, {}) and s in dfm.get(bb, {})]
        va = {m["seed"]: m[key] for m in metrics if m["arm"] == aa and m["unit"] == "all"}
        vb = {m["seed"]: m[key] for m in metrics if m["arm"] == bb and m["unit"] == "all"}
        d = np.array([va[s]-vb[s] for s in ss])
        t, p = stats.ttest_rel([va[s] for s in ss], [vb[s] for s in ss])
        supp.append(dict(family="F3c_corrected_single" if key == "late" else "F3b_corrected_single",
                         A=aa, B=bb, metric=metric, n=len(ss), seeds=ss,
                         per_seed_diff={str(s): float(v) for s, v in zip(ss, d)},
                         mean_diff=float(d.mean()), std_diff_ddof1=float(d.std(ddof=1)),
                         positive=int((d > 0).sum()), t=float(t), df=len(ss)-1, p_raw=float(p),
                         p_holm=float(p), ci95=ci95_diff(d), sign_test_p=sign_p(d),
                         **{"significant_holm_0.05": bool(p < 0.05)}))
    note("核定标签下 restoreIN 无 raw npz，无法重评 → F3 主族(main vs restoreIN)仅原标签历史口径可用；"
         "论文正文核定口径仅引用 main vs perwin（F3c/F3b_corrected）与 P1-B。旧0.8627/0.9831不得与核定0.9836/0.5176混排。")
    # 臂聚合（合并窗口 + 机组等权）
    arms = {}
    for arm in sorted(set(m["arm"] for m in metrics)):
        rows_all = [m for m in metrics if m["arm"] == arm and m["unit"] == "all"]
        seeds_ok = sorted(m["seed"] for m in rows_all)
        a = {"n": len(seeds_ok), "seeds": seeds_ok, "missing_seeds": [s for s in SEEDS if s not in seeds_ok],
             "label_version": "v2_corrected(P0-A)", "metrics": {}}
        for k in ("score", "late", "full", "ap", "f1", "precision", "recall", "fpr"):
            v = np.array([m[k] for m in rows_all], float)
            a["metrics"][k] = {"per_seed": {str(m["seed"]): m[k] for m in rows_all},
                               "mean": float(v.mean()), "std_ddof1": float(v.std(ddof=1)) if len(v) > 1 else None,
                               "std_ddof0": float(v.std(ddof=0)), "ci95_mean": ci95_mean(v)}
        ue = []
        for s in seeds_ok:
            uc = [m["score"] for m in metrics if m["arm"] == arm and m["seed"] == s and m["unit"] != "all" and m["score"] is not None]
            ue.append(float(np.mean(uc)))
        a["unit_equal_weight_score"] = {"per_seed": dict(zip([str(s) for s in seeds_ok], ue)),
                                        "mean": float(np.mean(ue)), "std_ddof1": float(np.std(ue, ddof=1)) if len(ue) > 1 else None}
        arms[arm] = a
    out = {"protocol": "核定标签v2重评分（audit.py方法独立复算）", "source_labels": "DS02_标签与基线复核_20261218/windows.csv",
           "n_test": 33692, "n_pos": int(Y.sum()), "n_late": int(L.sum()),
           "rescored_row_check": {"rows": len(metrics), "fields_checked": nchecked, "max_abs_diff": maxdiff},
           "arms": arms, "tests": tests, "supplementary_corrected": supp,
           "note": "score=paper5_full=(F1+AP_full+AUC_late+Precision+(1-FPR))/5；机组等权=4机组score均值；合并=全窗"}
    jdump(out, os.path.join(HERE, "corrected", "corrected_arms.json"))
    jdump({"tests": tests, "supplementary": supp}, os.path.join(HERE, "corrected", "corrected_paired.json"))
    with open(os.path.join(HERE, "corrected", "corrected_per_seed.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys())); w.writeheader(); w.writerows(metrics)
    print(f"A. 核定标签复算: {len(metrics)}行 vs rescored.csv 最大差 {maxdiff:.2e}; 配对{len(tests)}项+补充{len(supp)}项")
    return out

# ================================================================ B. 原标签 G1-G4 扩展（历史）
def original_label_extend():
    for k in ("g1", "g2", "g3", "g4"):
        s = jload(os.path.join(T10, f"{k}_summary_recomputed.json"))
        s["label_version"] = "historical_original_label（原标签，t10复算件；论文权威口径见 corrected/）"
        for fam, tests in s["tests"].items():
            for c in tests:
                d = list(c.get("per_seed_diff", {}).values())
                c["sign_test_p"] = sign_p(d) if d else None
                c["ci95"] = ci95_diff(d) if d else None
        for a, st in s["arms"].items():
            for mk, mm in st.items():
                v = [x for x in mm["per_seed"].values() if isinstance(x, float)]
                mm["ci95_mean"] = ci95_mean(v) if v else None
        jdump(s, os.path.join(HERE, "original_label", f"{k}_stats_extended.json"))
    print("B. 原标签G1-G4扩展（历史口径，加符号+CI）完成")

# ================================================================ C. P1-A 复算
def p1a_full_eval(scores, val_scores, y, yl, units):
    thr = float(np.percentile(val_scores, 99, method="linear"))
    cm = calc(y, yl, scores, scores > thr)
    _p = scores > thr; _y = np.asarray(y, bool)
    cm["FN"] = int((~_p & _y).sum()); cm["TN"] = int((~_p & ~_y).sum())
    cm["n_pos"] = int(_y.sum()); cm["n_neg"] = int((~_y).sum())
    prec, rec, fpr = cm["precision"], cm["recall"], cm["fpr"]
    f1 = cm["f1"]; ap = cm["ap"]; al = cm["late"]
    comp = (prec+f1+(1-fpr)+ap+al)/5
    per_unit = {}
    for u in np.unique(units):
        m = units == u
        cu = calc(y[m], yl[m], scores[m], scores[m] > thr)
        c5 = (cu["precision"]+cu["f1"]+(1-cu["fpr"])+cu["ap"]+cu["late"])/5 if None not in (cu["precision"], cu["f1"], cu["fpr"], cu["ap"], cu["late"]) else None
        per_unit[str(int(u))] = {"n": int(m.sum()), **cu, "composite5": c5,
                                 "auc_late": cu["late"], "auc_full": cu["full"], "ap_full": cu["ap"]}
    uc = [v["composite5"] for v in per_unit.values() if v["composite5"] is not None]
    def det(budget):
        t = float(np.percentile(val_scores, 100*(1-budget), method="linear"))
        return {"fpr_budget": budget, "threshold": t,
                "detection_rate": float((scores[y] > t).mean()) if y.sum() else None, "n_pos": int(y.sum())}
    return {"threshold_p99": thr, "composite5": comp, "auc_late": al, "auc_full": cm["full"],
            "auc_early": cm["early"], "ap_full": ap, "confusion": cm, "per_unit": per_unit,
            "unit_equal_weight_composite5": float(np.mean(uc)) if uc else None,
            "detection_1pct_fpr": det(0.01), "detection_5pct_fpr": det(0.05)}

def p1a_recompute():
    B = os.path.join(ROOT, "P1A_strict")
    arms = {"full": {}, "no": {}, "cnnae": {}}
    checks = []
    for arm in arms:
        for s in SEEDS:
            tag = f"p1a_{arm}_s{s}"
            pj = os.path.join(B, "per_seed", tag+".json")
            if os.path.exists(pj):
                j = jload(pj)
                z = np.load(os.path.join(B, "raw_scores", tag+".npz"))
                ev = p1a_full_eval(z["scores"], z["val_scores"], z["y"].astype(bool), z["yl"].astype(bool), z["units"])
                ref = j["p1a_eval"]
                md = 0.0
                for k in ("threshold_p99", "composite5", "auc_late", "auc_full", "ap_full", "unit_equal_weight_composite5"):
                    if not close(ev[k], ref[k], 1e-9, 1e-7): issue(f"P1A {tag} {k}: {ev[k]} vs {ref[k]}")
                    md = max(md, abs(ev[k]-ref[k]))
                for k in ("TP", "FP", "FN", "TN"):
                    if ev["confusion"][k] != ref["confusion"][k]: issue(f"P1A {tag} confusion {k}")
                for u, pu in ev["per_unit"].items():
                    for k in ("composite5", "auc_late", "ap_full"):
                        if not close(pu[k], ref["per_unit"][u][k], 1e-9, 1e-7): issue(f"P1A {tag} unit{u} {k}")
                for k in ("detection_1pct_fpr", "detection_5pct_fpr"):
                    if not close(ev[k]["detection_rate"], ref[k]["detection_rate"], 1e-9, 1e-7): issue(f"P1A {tag} {k}")
                assert int(z["y"].sum()) == 23257 and int(z["yl"].sum()) == 11629
                arms[arm][s] = ev
                checks.append({"tag": tag, "ok": True, "max_abs_diff": md, "strict_stats_sha256": j["strict_stats"]["stats_sha256"]})
            else:
                fj = os.path.join(B, "per_seed", tag+".FAILED.json")
                if os.path.exists(fj) and os.path.getsize(fj) > 0:
                    f = jload(fj)
                    arms[arm][s] = {"diverged": True, "diverged_epoch": f.get("diverged_epoch")}
                    checks.append({"tag": tag, "diverged": True, "diverged_epoch": f.get("diverged_epoch")})
                else:
                    issue(f"P1A {tag} 缺结果")
    # P1A-F Holm2 + 符号 + CI
    def comp(a, s): return arms[a][s]["composite5"]
    tests = []
    for aa, bb in [("full", "no"), ("full", "cnnae")]:
        ss = [s for s in SEEDS if not arms[aa][s].get("diverged") and not arms[bb][s].get("diverged")]
        d = np.array([comp(aa, s)-comp(bb, s) for s in ss])
        t, p = stats.ttest_rel([comp(aa, s) for s in ss], [comp(bb, s) for s in ss])
        tests.append(dict(family="P1A-F", A=aa, B=bb, metric="composite5@own_val_P99(v2)", n=len(ss), seeds=ss,
                          per_seed_diff={str(s): float(v) for s, v in zip(ss, d)},
                          mean_diff=float(d.mean()), std_diff_ddof1=float(d.std(ddof=1)),
                          positive=int((d > 0).sum()), t=float(t), df=len(ss)-1, p_raw=float(p),
                          ci95=ci95_diff(d), sign_test_p=sign_p(d)))
    for rec, adj in zip(tests, holm([c["p_raw"] for c in tests])):
        rec["p_holm"] = float(adj); rec["significant_holm_0.05"] = bool(adj < 0.05)
    ref = jload(os.path.join(B, "summary", "p1a_summary.json"))
    for rec in tests:
        r = next(x for x in ref["tests_P1A_F"] if x["a"] == rec["A"] and x["b"] == rec["B"])
        for k, v in [("n", rec["n"]), ("mean_diff", rec["mean_diff"]), ("p_raw", rec["p_raw"]),
                     ("p_holm", rec["p_holm"]), ("sign_test_p", rec["sign_test_p"])]:
            if not close(v, r[k], 1e-9, 1e-6): issue(f"P1A-F {rec['A']}-{rec['B']} {k}: {v} vs {r[k]}")
        if not close(rec["ci95"][0], r["ci95"][0], 1e-9, 1e-6): issue(f"P1A-F {rec['A']}-{rec['B']} ci95")
    # 臂汇总核对
    agg = {}
    for arm in arms:
        ss = [s for s in SEEDS if not arms[arm][s].get("diverged")]
        cv = [arms[arm][s]["composite5"] for s in ss]
        agg[arm] = {"n": len(ss), "composite5_mean": float(np.mean(cv)), "composite5_std_ddof1": float(np.std(cv, ddof=1)),
                    "composite5_per_seed": {str(s): arms[arm][s]["composite5"] for s in ss},
                    "composite5_ci95_mean": ci95_mean(cv),
                    "auc_late_mean": float(np.mean([arms[arm][s]["auc_late"] for s in ss])),
                    "ap_full_mean": float(np.mean([arms[arm][s]["ap_full"] for s in ss])),
                    "unit_equal_weight_mean": float(np.mean([arms[arm][s]["unit_equal_weight_composite5"] for s in ss])),
                    "det_1pct_mean": float(np.mean([arms[arm][s]["detection_1pct_fpr"]["detection_rate"] for s in ss])),
                    "det_5pct_mean": float(np.mean([arms[arm][s]["detection_5pct_fpr"]["detection_rate"] for s in ss])),
                    "diverged_seeds": [s for s in SEEDS if arms[arm][s].get("diverged")]}
        r = ref["arms"][arm]
        for k in ("composite5_mean", "composite5_std_ddof1", "auc_late_mean", "ap_full_mean", "unit_equal_weight_mean", "det_1pct_mean", "det_5pct_mean"):
            if not close(agg[arm][k], r[k], 1e-9, 1e-6): issue(f"P1A arm {arm} {k}: {agg[arm][k]} vs {r[k]}")
    # 传统基线（确定性单次，描述性）
    trad = {}
    for name in ("mad", "pca", "knn", "lof", "ols"):
        j = jload(os.path.join(B, "per_seed", f"p1a_{name}.json"))
        z = np.load(os.path.join(B, "raw_scores", f"p1a_{name}.npz"))
        ev = p1a_full_eval(z["scores"], z["val_scores"], z["y"].astype(bool), z["yl"].astype(bool), z["units"])
        if not close(ev["composite5"], j["composite5"], 1e-9, 1e-7): issue(f"P1A trad {name} composite5")
        trad[name] = {"composite5": ev["composite5"], "threshold_p99": ev["threshold_p99"],
                      "unit_equal_weight": ev["unit_equal_weight_composite5"]}
        if not close(trad[name]["composite5"], ref["traditional_descriptive"][name]["composite5"], 1e-9, 1e-6):
            issue(f"P1A trad {name} vs summary")
    out = {"experiment": "P1A_strict", "label_version": "v2_hsrow_20261218", "primary_metric": "composite5@own_val_P99",
           "arms": agg, "tests": tests, "traditional_descriptive": trad, "run_checks": checks,
           "note": "composite5=(Precision+F1+(1-FPR)+AP_full+AUC_late)/5，与paper5_full同式；strict-stats仅1715训练窗float64总体std+1e-6"}
    jdump(out, os.path.join(HERE, "p1a", "p1a_recomputed.json"))
    print(f"C. P1-A 复算完成: {sum(len(v) for v in arms.values())} arm_seeds, 传统5法; 问题{len(ISSUES)}累计")
    return out

# ================================================================ D. P1-B 复算
def p1b_recompute(p1a):
    B = os.path.join(ROOT, "P1B_entry")
    IN = {}
    for s in SEEDS:
        tag = f"p1b_in_s{s}"
        j = jload(os.path.join(B, "per_seed", tag+".json"))
        z = np.load(os.path.join(B, "raw_scores", tag+".npz"))
        ev = p1a_full_eval(z["scores"], z["val_scores"], z["y"].astype(bool), z["yl"].astype(bool), z["units"])
        for k in ("composite5", "auc_late"):
            if not close(ev[k], j["p1a_eval"][k], 1e-9, 1e-7): issue(f"P1B {tag} {k}")
        assert j["internal_in"] is True
        IN[s] = ev
    ID = {s: p1a["arms"]["full"]["composite5_per_seed"][str(s)] for s in SEEDS}
    ID_late = {}
    Bj = os.path.join(ROOT, "P1A_strict")
    for s in SEEDS:
        j = jload(os.path.join(Bj, "per_seed", f"p1a_full_s{s}.json"))
        ID_late[s] = j["p1a_eval"]["auc_late"]
    ref = jload(os.path.join(B, "summary", "p1b_summary.json"))
    tests = []
    for metric, idv, inv in [("composite5", ID, {s: IN[s]["composite5"] for s in SEEDS}),
                             ("auc_late", ID_late, {s: IN[s]["auc_late"] for s in SEEDS})]:
        d = np.array([idv[s]-inv[s] for s in SEEDS])
        t, p = stats.ttest_rel([idv[s] for s in SEEDS], [inv[s] for s in SEEDS])
        rec = dict(family="P1B-F exploratory", A="ID(P1A full)", B="IN(internal-in)", metric=metric, n=5, seeds=SEEDS,
                   per_seed_diff={str(s): float(v) for s, v in zip(SEEDS, d)},
                   mean_diff=float(d.mean()), std_diff_ddof1=float(d.std(ddof=1)),
                   positive=int((d > 0).sum()), t=float(t), df=4, p_raw=float(p),
                   p_holm=float(p), ci95=ci95_diff(d), sign_test_p=sign_p(d),
                   ID_mean=float(np.mean([idv[s] for s in SEEDS])), IN_mean=float(np.mean([inv[s] for s in SEEDS])),
                   **{"significant_holm_0.05": bool(p < 0.05)})
        r = next(x for x in ref["tests"] if x["metric"] == metric)
        for k, v in [("mean_diff_ID_minus_IN", rec["mean_diff"]), ("t", rec["t"]), ("p_raw", rec["p_raw"]), ("sign_test_p", rec["sign_test_p"])]:
            if not close(v, r[k], 1e-9, 1e-6): issue(f"P1B {metric} {k}: {v} vs {r[k]}")
        tests.append(rec)
    out = {"experiment": "P1B_entry", "single_factor": "encoder internal IN keep vs remove（外部strict-stats全同）",
           "IN_per_seed": {str(s): {"composite5": IN[s]["composite5"], "auc_late": IN[s]["auc_late"],
                                    "unit_equal_weight": IN[s]["unit_equal_weight_composite5"]} for s in SEEDS},
           "tests": tests, "note": "探索性单检验/指标；ID侧=P1-A full复算值；历史旧标签IN0.8627/ID0.9831仅背景"}
    jdump(out, os.path.join(HERE, "p1b", "p1b_recomputed.json"))
    print("D. P1-B 复算完成")
    return out

# ================================================================ E. P1-C 核验
def p1c_verify():
    ev = csvload(os.path.join(P1C, "events.csv"))
    pu = csvload(os.path.join(P1C, "per_unit_metrics.csv"))
    summ = jload(os.path.join(P1C, "summary.json"))
    # 事件计数核对（全部模式）
    cnt = {}
    for r in ev:
        k = (r["arm"], r["seed"], r["unit"], r["mode"])
        cnt.setdefault(k, {"FA": 0, "DET": 0, "CROSS": 0})
        cnt[k][r["class"]] += 1
    nchecked = 0
    for r in pu:
        k = (r["arm"], r["seed"], r["unit"], r["mode"])
        c = cnt.get(k, {"FA": 0, "DET": 0, "CROSS": 0})
        for cls, fld in [("FA", "n_fa"), ("DET", "n_det"), ("CROSS", "n_cross")]:
            if c[cls] != int(r[fld]): issue(f"P1C {k} {cls}: events {c[cls]} vs per_unit {r[fld]}")
            nchecked += 1
        # 健康小时与FA率
        onset = int(r["onset_idx"]); cal = int(r["cal_b"])
        hh = (onset-cal)/60.0
        if not close(hh, float(r["healthy_hours"]), 1e-9, 1e-9): issue(f"P1C {k} healthy_hours")
        if r["confirmed_healthy"] == "True":
            rate = c["FA"]*100.0/hh if hh > 0 else None
            if rate is not None and not close(rate, float(r["fa_per_100h"]), 1e-7, 1e-7): issue(f"P1C {k} fa_per_100h")
        # 首次检出延迟 = 首个DET事件确认窗(confirm_idx) − onset（k=3确认口径）
        dets = [int(x["confirm_idx"]) for x in ev if (x["arm"], x["seed"], x["unit"], x["mode"]) == k and x["class"] == "DET"]
        if dets:
            dw = min(dets)-onset
            if not close(dw, float(r["first_det_delay_windows"]), 1e-9, 1e-9): issue(f"P1C {k} delay_windows")
            delay = dw/60.0
            if not close(delay, float(r["first_det_delay_hours"]), 1e-9, 1e-7): issue(f"P1C {k} delay")
        elif r["missed"] != "True":
            issue(f"P1C {k} 无DET但missed!=True")
    # summary.json（global模式）聚合核对 + 合并口径
    g = {}
    for r in pu:
        if r["mode"] == "global":
            g.setdefault((r["arm"], r["seed"]), []).append(r)
    arm_agg = {}
    for key, s in summ.items():
        arm, seed = key.rsplit("_s", 1)
        rows = g.get((arm, seed), [])
        if len(rows) != 4: issue(f"P1C summary {key}: global行数{len(rows)}!=4"); continue
        rates = [float(r["fa_per_100h"]) for r in rows]
        delays = [float(r["first_det_delay_hours"]) for r in rows if r["first_det_delay_hours"]]
        if not close(float(np.mean(rates)), s["fa_per_100h_mean"], 1e-9, 1e-7): issue(f"P1C {key} fa_mean")
        if not close(float(np.median(delays)), s["median_delay_hours"], 1e-9, 1e-7): issue(f"P1C {key} median_delay")
        if sum(1 for r in rows if r["missed"] == "False") != s["det_units"]: issue(f"P1C {key} det_units")
        if sum(1 for r in rows if r["fa_budget_ok"] == "True") != s["budget_ok_units"]: issue(f"P1C {key} budget_ok")
        if sum(int(r["n_cross"]) for r in rows) != s["cross_total"]: issue(f"P1C {key} cross_total")
        pooled = sum(int(r["n_fa"]) for r in rows)*100.0/sum(float(r["healthy_hours"]) for r in rows)
        arm_agg.setdefault(arm, {})[seed] = {"fa_unit_equal_mean": float(np.mean(rates)), "fa_pooled_per_100h": pooled,
                                             "median_delay_hours": float(np.median(delays)),
                                             "det_units": s["det_units"], "budget_ok_units": s["budget_ok_units"]}
    # 臂级（种子为重复单位）
    arm_stats = {}
    for arm, sd in arm_agg.items():
        seeds = sorted(sd, key=int)
        ue = [sd[s]["fa_unit_equal_mean"] for s in seeds]
        po = [sd[s]["fa_pooled_per_100h"] for s in seeds]
        dl = [sd[s]["median_delay_hours"] for s in seeds]
        arm_stats[arm] = {"n_seeds": len(seeds), "seeds": [int(s) for s in seeds],
                          "fa_unit_equal": {"mean": float(np.mean(ue)), "std_ddof1": float(np.std(ue, ddof=1)) if len(ue) > 1 else None, "per_seed": dict(zip(seeds, ue))},
                          "fa_pooled": {"mean": float(np.mean(po)), "std_ddof1": float(np.std(po, ddof=1)) if len(po) > 1 else None, "per_seed": dict(zip(seeds, po))},
                          "median_delay_hours": {"mean": float(np.mean(dl)), "std_ddof1": float(np.std(dl, ddof=1)) if len(dl) > 1 else None, "per_seed": dict(zip(seeds, dl))},
                          "budget_ok_units_per_seed": {s: sd[s]["budget_ok_units"] for s in seeds}}
    out = {"experiment": "P1C_event_level", "protocol": "p1c_protocol.json（k=3确认/严格>/分段不串接/预算≤1次100健康h）",
           "event_count_checks": nchecked, "summary_keys_checked": len(summ),
           "arm_stats_seed_unit": arm_stats,
           "note": "fa_unit_equal=机组等权FA率的种子均值；fa_pooled=合并健康小时FA率的种子均值；传统臂seed0确定性单次仅描述；no臂n=4(s456发散)"}
    jdump(out, os.path.join(HERE, "p1c", "p1c_recomputed.json"))
    print(f"E. P1-C 核验完成: 事件计数核对{nchecked}项, summary {len(summ)}键")
    return out

# ================================================================ F. 机器可读汇总
def machine_readable(corrected, p1a, p1b, p1c):
    MR = os.path.join(HERE, "machine_readable")
    os.makedirs(MR, exist_ok=True)
    rows = []
    # 核定标签 G1-G4（权威）
    for arm, a in corrected["arms"].items():
        for k, mm in a["metrics"].items():
            for s, v in mm["per_seed"].items():
                rows.append(dict(experiment="G1-G4_corrected", arm=arm, seed=s, metric=k, value=v,
                                 status="converged", label_version="v2_corrected", protocol="main DS02 (original runs, corrected labels)",
                                 source="corrected/corrected_per_seed.csv"))
    # P1-A
    for arm, a in p1a["arms"].items():
        for s, v in a["composite5_per_seed"].items():
            rows.append(dict(experiment="P1A_strict", arm=arm, seed=s, metric="composite5", value=v,
                             status="converged", label_version="v2_hsrow_20261218", protocol="strict train-window-only stats",
                             source="p1a/p1a_recomputed.json"))
    for arm, a in p1a["arms"].items():
        for s in a["diverged_seeds"]:
            rows.append(dict(experiment="P1A_strict", arm=arm, seed=s, metric="composite5", value="",
                             status="diverged", label_version="v2_hsrow_20261218", protocol="strict", source="per_seed FAILED"))
    # P1-B
    for s, v in p1b["IN_per_seed"].items():
        for k in ("composite5", "auc_late"):
            rows.append(dict(experiment="P1B_entry", arm="IN", seed=s, metric=k, value=v[k],
                             status="converged", label_version="v2_hsrow_20261218", protocol="strict + internal-in",
                             source="p1b/p1b_recomputed.json"))
    # P1-C（臂级种子重复）
    for arm, a in p1c["arm_stats_seed_unit"].items():
        for s, v in a["fa_unit_equal"]["per_seed"].items():
            rows.append(dict(experiment="P1C_event", arm=arm, seed=s, metric="fa_per_100h_unit_equal", value=v,
                             status="ok", label_version="v2_hsrow_20261218", protocol="k3 confirm, global P99",
                             source="p1c/p1c_recomputed.json"))
        for s, v in a["fa_pooled"]["per_seed"].items():
            rows.append(dict(experiment="P1C_event", arm=arm, seed=s, metric="fa_per_100h_pooled", value=v,
                             status="ok", label_version="v2_hsrow_20261218", protocol="k3 confirm, global P99",
                             source="p1c/p1c_recomputed.json"))
    with open(os.path.join(MR, "results_long.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # comparisons
    comps = []
    def add(tests, exp, lab):
        for c in tests:
            comps.append(dict(experiment=exp, family=c["family"], A=c["A"], B=c["B"], metric=c.get("metric", "paper5_full"),
                              n=c["n"], seeds=";".join(map(str, c.get("seeds", []))),
                              mean_diff=c["mean_diff"], std_diff_ddof1=c["std_diff_ddof1"],
                              t=c.get("t"), df=c.get("df"), p_raw=c["p_raw"], p_holm=c.get("p_holm"),
                              sign_test_p=c.get("sign_test_p"),
                              ci95_lo=c["ci95"][0] if c.get("ci95") else "", ci95_hi=c["ci95"][1] if c.get("ci95") else "",
                              positive=c.get("positive"), label_version=lab,
                              **{"significant_holm_0.05": c.get("significant_holm_0.05")}))
    add(corrected["tests"], "G1-G4_corrected", "v2_corrected")
    add(corrected["supplementary_corrected"], "G1-G4_corrected", "v2_corrected")
    add(p1a["tests"], "P1A_strict", "v2_hsrow_20261218")
    add(p1b["tests"], "P1B_entry", "v2_hsrow_20261218")
    with open(os.path.join(MR, "comparisons.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0].keys())); w.writeheader(); w.writerows(comps)
    # arms_summary
    arms_rows = []
    for arm, a in corrected["arms"].items():
        m = a["metrics"]["score"]
        arms_rows.append(dict(experiment="G1-G4_corrected", arm=arm, metric="paper5_full", n=a["n"],
                              mean=m["mean"], std_ddof1=m["std_ddof1"], std_ddof0=m["std_ddof0"],
                              ci95_lo=m["ci95_mean"][0] if m["ci95_mean"] else "", ci95_hi=m["ci95_mean"][1] if m["ci95_mean"] else "",
                              unit_equal_weight_mean=a["unit_equal_weight_score"]["mean"], label_version="v2_corrected"))
    for arm, a in p1a["arms"].items():
        arms_rows.append(dict(experiment="P1A_strict", arm=arm, metric="composite5", n=a["n"],
                              mean=a["composite5_mean"], std_ddof1=a["composite5_std_ddof1"], std_ddof0="",
                              ci95_lo=a["composite5_ci95_mean"][0], ci95_hi=a["composite5_ci95_mean"][1],
                              unit_equal_weight_mean=a["unit_equal_weight_mean"], label_version="v2_hsrow_20261218"))
    with open(os.path.join(MR, "arms_summary.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(arms_rows[0].keys())); w.writeheader(); w.writerows(arms_rows)
    print(f"F. 机器可读: results_long {len(rows)}行 / comparisons {len(comps)}行 / arms_summary {len(arms_rows)}行")

def main():
    corrected = corrected_recompute()
    original_label_extend()
    p1a = p1a_recompute()
    p1b = p1b_recompute(p1a)
    p1c = p1c_verify()
    machine_readable(corrected, p1a, p1b, p1c)
    verif = {"task": "t11交付准备（captain 2026-12-19指令）", "scope": "G1-G4/P1-A/P1-B/P1-C（已完成验收组）",
             "excluded": "T16未完成(runner进行中)；G5/G6不在本批清单；T17-T22未开始",
             "authoritative_label": "v2_corrected(P0-A windows.csv)", "issues": ISSUES, "notes": NOTES,
             "all_ok": len(ISSUES) == 0}
    jdump(verif, os.path.join(HERE, "t11_prep_verification.json"))
    print("="*60); print("ISSUES:", len(ISSUES))
    for i in ISSUES: print(" -", i)
    print("ALL_OK" if not ISSUES else "MISMATCH_FOUND")
    return 0 if not ISSUES else 1

if __name__ == "__main__":
    sys.exit(main())
