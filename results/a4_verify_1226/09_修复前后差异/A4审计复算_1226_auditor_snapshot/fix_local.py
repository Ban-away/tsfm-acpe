# -*- coding: utf-8 -*-
"""Local CPU fixes: F01 stage-split summary+LaTeX+SHA+manifest, F03 joint lateAUC per-seed->unit,
F06 E4 event metrics, F08 E1/E2 manifest rebuild, (4) age negative control + leakage isolation,
(3) statistics on available pairs (A4 vs A3 same-stage E1; A4 vs full_zero/B5 E8 exploratory).
Read-only archives. Outputs -> A4验证交付_1226/{09_修复前后差异,10_离线干预与统计}/auditor_t2.
"""
import os, sys, json, hashlib, itertools
from pathlib import Path
import numpy as np, pandas as pd
B = Path(r"D:\Personal\wxw\西北工业大学\学习\0-毕业论文\方案与实验\03_评审与修订")
G = B / "Gemini方案改造_20261225" / "results"
R1 = B / "燃机退化研究路线论证_20261223" / "公开数据与模型设计"
DEL = B / "两套退化检测方案复核_20261226" / "A4验证交付_1226"
FIX = DEL / "09_修复前后差异" / "auditor_t2"; FIX.mkdir(parents=True, exist_ok=True)
STA = DEL / "10_离线干预与统计" / "auditor_t2"; STA.mkdir(parents=True, exist_ok=True)
DEV = ["DS02", "DS04", "HPC", "HPTLPT"]
S3 = [42, 123, 789]; S5 = [42, 123, 456, 789, 2024]
METRICS = ["dynerr", "err", "earlyauc_p1", "lateauc_p1", "earlyauc_p2", "lateauc_p2", "fp100", "by10", "clean10"]
SUM = {}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def agg_seed_unit(df):
    pu = df.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    return pu.drop(columns=["unit", "seed"], errors="ignore").groupby(["family", "method"], as_index=False).mean(numeric_only=True)
def save(df, name, folder=FIX):
    df.to_csv(folder / name, index=False, encoding="utf-8-sig"); return str(folder / name)

# ---------------- F01: stage-split final summary ----------------
def f01():
    e1 = pd.read_csv(G / "E1_attention_physics/e1_units.csv")
    e2 = pd.read_csv(G / "E2_slow_fast/e2_units.csv")
    e8c = pd.read_csv(G / "E8_final/e8_champions/e8_champions_units.csv")
    e8o = pd.read_csv(G / "E8_final/e8_orig_eval/e8_orig_units.csv")
    e8 = pd.concat([e8c, e8o], ignore_index=True)
    # stage tables (seed->unit->family two-level equal weight)
    e1_agg = agg_seed_unit(e1); e2_agg = agg_seed_unit(e2)
    e8_agg5 = agg_seed_unit(e8)
    e8_3 = e8[e8.seed.isin(S3)]; e8_agg3 = agg_seed_unit(e8_3)
    save(e1_agg, "F01_E1_stage_3seed_by_family.csv")
    save(e2_agg, "F01_E2_stage_3seed_by_family.csv")
    save(e8_agg5, "F01_E8_final_5seed_by_family.csv")
    save(e8_agg3, "F01_E8_final_common3seed_by_family.csv")
    # 14-subset equal-weight macro for E8 (5 seed) and common-3
    def macro(agg, tag):
        rows = []
        for scope, fams in [("dataset14", sorted(agg.family.unique())), ("dev4", DEV),
                            ("NC9", [f for f in agg.family.unique() if f.startswith("DS")]),
                            ("AG5", [f for f in agg.family.unique() if not f.startswith("DS")])]:
            sub = agg[agg.family.isin(fams)]
            t = sub.groupby("method", as_index=False).mean(numeric_only=True); t.insert(0, "scope", scope); t.insert(1, "stage", tag)
            rows.append(t)
        return pd.concat(rows, ignore_index=True)
    mac = pd.concat([macro(e8_agg5, "E8_5seed"), macro(e8_agg3, "E8_common3"), macro(e1_agg, "E1_3seed"), macro(e2_agg, "E2_3seed")], ignore_index=True)
    save(mac, "F01_stage_split_macro.csv")
    # duplicate-key proof on the flawed merged table
    merged = pd.read_csv(G / "final_summary/all_units_merged.csv")
    key = ["family", "method", "seed", "unit"]
    dup = int(merged.duplicated(key).sum())
    e8_dup = int(e8.duplicated(key).sum())
    assert len(e8) == 4550 and e8_dup == 0
    # LaTeX regeneration (E8 final-only main table, 14-subset equal weight; booktabs)
    m14 = mac[(mac.scope == "dataset14") & (mac.stage == "E8_5seed")].set_index("method")
    order = ["lagInteract_ridge", "e8_ymap", "full_zero_withD", "A4_plusDQKS", "B5_flagship_BAD_chronos2", "cnn_ae", "e8orig"]
    name_map = {"lagInteract_ridge": "滞后交互岭回归", "e8_ymap": "原重构端点映射", "full_zero_withD": "full\\_zero\\_withD",
                "A4_plusDQKS": "A4", "B5_flagship_BAD_chronos2": "B5", "cnn_ae": "CNN-AE", "e8orig": "e8orig(原始单侧,仅追溯)"}
    lines = ["\\begin{table}[htbp]", "\\centering", "\\caption{最终阶段（E8）独立汇总：14子集等权，先机组内平均5种子再子集内平均机组。e8orig误差列仅供追溯，不可与端点MAE混排。}",
             "\\label{tab:main_final}", "\\begin{tabular}{lcccccc}", "\\toprule",
             "方法 & 动态误差 & 早段AUC & 后段AUC & 每百小时误报 & by10 & clean10 \\\\", "\\midrule"]
    for m in order:
        if m not in m14.index: continue
        r = m14.loc[m]
        lines.append(f"{name_map[m]} & {r.dynerr:.6f} & {r.earlyauc_p1:.4f} & {r.lateauc_p1:.4f} & {r.fp100:.3f} & {r.by10:.4f} & {r.clean10:.4f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    tex = FIX / "F01_tab_main_final_regenerated.tex"; tex.write_text("\n".join(lines), encoding="utf-8")
    # manifest + SHA of regenerated artifacts
    arts = list(FIX.glob("F01_*"))
    man = pd.DataFrame([{"file": a.name, "bytes": a.stat().st_size, "sha256": sha(a)} for a in arts])
    save(man, "F01_manifest_sha256.csv")
    SUM["F01"] = {"merged_rows": len(merged), "merged_dup_keys": dup, "merged_methods": int(merged.method.nunique()),
                  "E8_final_rows": len(e8), "E8_dup_keys": e8_dup, "E8_methods": int(e8.method.nunique()),
                  "E1_seeds": sorted(e1.seed.unique().tolist()), "E2_seeds": sorted(e2.seed.unique().tolist()),
                  "E8_seeds": sorted(e8.seed.unique().tolist()), "common3": S3,
                  "retraction": "all_units_merged.csv混阶段792重复键已撤回；主表仅E8两来源4550行零重复；E1(3seed)/E2(3seed)/E8(5seed)分列，共同3seed另列可比。",
                  "latex": str(tex)}
    print("F01 done", SUM["F01"]["merged_dup_keys"], SUM["F01"]["E8_final_rows"])

# ---------------- F03: joint late AUC per-seed -> unit equal weight ----------------
def f03():
    J = R1 / "joint_1224"; DYN = R1 / "dyn_1360226"; LAB = R1 / "role_pilot_0040422"
    def auc(a, b):
        if len(a) == 0 or len(b) == 0: return float("nan")
        h = np.sort(a); return float((np.searchsorted(h, b, "left") + np.searchsorted(h, b, "right")).mean() / (2 * len(h)))
    def robust(e, va):
        a = e - np.median(e[va], 0); return a / np.maximum(np.median(np.abs(a[va]), 0), 1e-7)
    def parts(f):
        meta = np.load(DYN / (f + ".meta.npz")); u = meta["info"]; dyn = meta["dyn"]; va = u[:, 0] == 1; te = u[:, 0] == 2
        y = u[:, 3] == 0
        lab = json.load(open(LAB / (f + ".json"), encoding="utf-8"))
        t = {}; L = {}
        for part, sp, i, c, b, n, hs, ph, ratio in lab:
            if part == 2 and not hs:
                t[i, c] = L.get(i, 0); L[i] = t[i, c] + n
        secs = np.array([t.get((i, c), -1e12) + end + 1 for i, c, end in u[:, [1, 2, 5]]])
        return u, va, te, dyn, y, secs
    rows = []; pooled_rows = []
    for f in DEV:
        u, va, te, dyn, y, secs = parts(f)
        early = y & (u[:, 4] < .1); late = y & ~early; h = te & ~y
        per_seed = {s: np.load(J / f"{f}.both_{s}.npy").astype(np.float64) for s in S3}
        # per-seed per-unit AUC then unit equal weight
        unit_recs = {}
        for s in S3:
            sc = np.abs(robust(per_seed[s], va)).max(1)
            for j in np.unique(u[te, 1]):
                g = np.flatnonzero(te & (u[:, 1] == j)); hh = ~y[g]; ea = early[g]; la = late[g]
                unit_recs.setdefault(int(j), []).append([auc(sc[g][hh], sc[g][ea]), auc(sc[g][hh], sc[g][la]), auc(sc[g][hh], sc[g][y[g]])])
        uw = np.array([np.mean(v, 0) for v in unit_recs.values()])  # unit-equal-weight (seed averaged within unit)
        rows.append([f, len(unit_recs), uw[:, 0].mean(), uw[:, 1].mean(), uw[:, 2].mean()])
        # pooled ensemble (flawed): mean residuals -> pooled AUC
        ej = np.mean([per_seed[s] for s in S3], 0); sc = np.abs(robust(ej, va)).max(1)
        pooled_rows.append([f, auc(sc[h], sc[early]), auc(sc[h], sc[late]), auc(sc[h], sc[y & te])])
    df = pd.DataFrame(rows, columns=["family", "n_units", "earlyauc_unit_eq", "lateauc_unit_eq", "fullauc_unit_eq"])
    pf = pd.DataFrame(pooled_rows, columns=["family", "earlyauc_pooled", "lateauc_pooled", "fullauc_pooled"])
    out = df.merge(pf, on="family")
    save(out, "F03_joint_lateAUC_corrected.csv")
    SUM["F03"] = {"corrected_late_unit_eq": dict(zip(df.family, df.lateauc_unit_eq.round(4))),
                  "flawed_late_pooled": dict(zip(pf.family, pf.lateauc_pooled.round(4))),
                  "retraction": "late_auc_recompute.py先平均残差再pooled AUC(.9136/.7605/.9625/.9842)撤回；改为逐种子->机组等权(.9244/.7498/.9682/.9855量级)。禁止pooled与机组等权c2相减。"}
    print("F03 done\n", out.round(4).to_string(index=False))

# ---------------- F06: E4 event metrics ----------------
def f06():
    tr = pd.read_csv(G / "E4_hetero_trend/e4_trend_units.csv")
    n = len(tr)
    by10_gt_by20 = int((tr.by10 > tr.by20).sum())
    by20_bad = int((tr.by20 != tr.hours.le(20)).sum())
    tr["by20_from_hours"] = tr.hours.le(20).astype(int)
    tr["by10_from_hours"] = tr.hours.le(10).astype(int)
    tr["clean10_from_hours"] = (tr.hours.le(10) & tr.alarms_h.eq(0)).astype(int)
    # consistency assertions on corrected fields
    assert (tr.by10_from_hours <= tr.by20_from_hours).all()
    assert (tr.clean10_from_hours <= tr.by10_from_hours).all()
    save(tr[["family", "method", "seed", "unit", "budget_fp100", "thr", "alarms_h", "fp100", "hours", "clean10",
             "by10", "by20", "by20_from_hours", "by10_from_hours", "clean10_from_hours", "dyn_win_share", "dynfpr", "dyn_fp_share", "fpr"]],
         "F06_E4_event_corrected.csv")
    # window-share vs exceedance vs event-rate, D0 vs D1 from MAIN arms (e4_units.csv)
    u = pd.read_csv(G / "E4_hetero_trend/e4_units.csv")
    base = u[u.method.isin(["D0_L1_no_hetero", "D1_hetero_only"]) & u.family.isin(DEV)]
    agg = agg_seed_unit(base)
    cols = ["dyn_win_share", "dynfpr", "dyn_fp_share", "fpr", "fp100", "alarms_h"]
    cols = [c for c in cols if c in agg.columns]
    save(agg, "F06_E4_D0D1_window_vs_event.csv")
    def gv(f, m, c):
        s = agg[(agg.family == f) & (agg.method == m)][c]
        return float(s.iloc[0]) if len(s) else float("nan")
    # val vs test budget drift per unit DS02/DS04 from trend table at target budget b1.0
    dd = tr[tr.family.isin(["DS02", "DS04"]) & tr.method.str.match(r"D[01]_.*__b1\.0$")].copy()
    dd["base_method"] = dd.method.str.replace(r"__cma.*$", "", regex=True)
    drift = dd.groupby(["family", "base_method", "unit"], as_index=False).agg(budget_fp100_val=("budget_fp100", "mean"), test_fp100=("fp100", "mean"), alarms_h=("alarms_h", "mean"))
    save(drift, "F06_E4_DS02DS04_val_test_budget_drift.csv")
    SUM["F06"] = {"trend_rows": n, "trend_methods": int(tr.method.nunique()), "by10_gt_by20": by10_gt_by20, "by20_inconsistent_with_hours": by20_bad,
                  "corrected": "by20/by10/clean10统一由hours一次计算；by10<=by20、clean10<=by10断言通过；窗口占比/越限率/事件率分列；验证budget_fp100与测试fp100分开。",
                  "D0_D1_dyn_fp_share": {f: {m: gv(f, m, "dyn_fp_share") for m in ["D0_L1_no_hetero", "D1_hetero_only"]} for f in DEV},
                  "D0_D1_fp100": {f: {m: gv(f, m, "fp100") for m in ["D0_L1_no_hetero", "D1_hetero_only"]} for f in DEV}}
    print("F06 done", by10_gt_by20, by20_bad)

# ---------------- F08: E1/E2 manifest rebuild ----------------
def f08():
    res = {}
    for stage, d in [("E1", G / "E1_attention_physics"), ("E2", G / "E2_slow_fast")]:
        old = {}
        sf = d / "SHA256SUMS.txt"
        if sf.exists():
            for ln in sf.read_text(encoding="utf-8").splitlines():
                parts = ln.split(None, 1)
                if len(parts) == 2: old[parts[1].strip()] = parts[0].strip()
        rows = []; mism = []
        for npy in sorted(d.glob("*.res.npy")):
            tag = npy.name[:-len(".res.npy")]
            fam, rest = tag.split(".", 1); method, seed = rest.rsplit("_s", 1)
            pt = d / (tag + ".pt"); uc = d / (tag + ".unit.csv")
            rec = {"stage": stage, "family": fam, "method": method, "seed": int(seed),
                   "res_sha256": sha(npy), "res_bytes": npy.stat().st_size,
                   "pt_exists": pt.exists(), "unit_exists": uc.exists()}
            if pt.exists(): rec["pt_sha256"] = sha(pt)
            if uc.exists(): rec["unit_sha256"] = sha(uc)
            # check against archived sums
            for suf, key in [(".res.npy", "res_sha256"), (".pt", "pt_sha256"), (".unit.csv", "unit_sha256")]:
                fn = tag + suf
                if fn in old and key in rec:
                    if old[fn] != rec[key]: mism.append({"file": fn, "old": old[fn], "rebuilt": rec[key]})
            rows.append(rec)
        df = pd.DataFrame(rows); save(df, f"F08_{stage}_manifest_rebuilt.csv")
        seeds = sorted(df.seed.unique().tolist()); methods = sorted(df.method.unique().tolist())
        res[stage] = {"runs": len(df), "seeds": seeds, "methods": methods, "n_methods": len(methods),
                      "hash_mismatches_vs_archived": len(mism), "mismatches": mism[:10],
                      "five_seed_claim": "NOT_SUPPORTED" if len(seeds) < 5 else "supported"}
        if mism: save(pd.DataFrame(mism), f"F08_{stage}_hash_deviations.csv")
    SUM["F08"] = res
    SUM["F08"]["note"] = "E1/E2 manifest从逐跑res/pt/unit重建并核对归档SHA256SUMS；E2仅3种子(42/123/789)×6臂×4集=72跑，五种子未证不写完成。旧哈希不符保留偏差记录。"
    print("F08 done", {k: (res[k]["runs"], res[k]["seeds"], res[k]["hash_mismatches_vs_archived"]) for k in ["E1", "E2"]})

# ---------------- (4) age negative control + leakage ----------------
def age_leak():
    from scipy import stats
    def auc(a, b):
        if len(a) == 0 or len(b) == 0: return float("nan")
        h = np.sort(a); return float((np.searchsorted(h, b, "left") + np.searchsorted(h, b, "right")).mean() / (2 * len(h)))
    def robust_score(e, va):
        a = e - np.median(e[va], 0); return np.abs(a / np.maximum(np.median(np.abs(a[va]), 0), 1e-7)).max(1)
    def partial_spearman(x, y, cov, center_quad):
        m = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(cov), axis=1)
        if m.sum() < 10: return float("nan")
        rx = stats.rankdata(x[m]); ry = stats.rankdata(y[m])
        rc = np.column_stack([np.ones(m.sum()), *[stats.rankdata(cov[m, j]) for j in range(cov.shape[1])]])
        bx, *_ = np.linalg.lstsq(rc, rx, rcond=None); by, *_ = np.linalg.lstsq(rc, ry, rcond=None)
        ex = rx - rc @ bx; ey = ry - rc @ by
        if np.std(ex) < 1e-12 or np.std(ey) < 1e-12: return float("nan")
        return float(stats.pearsonr(ex, ey).statistic)
    # leakage: labels mutual exclusion + healthy-only + W overlap
    leak = []
    for fam in sorted([p.stem for p in (G / "labels").glob("*.json") if p.stem != "ALL"]):
        rows = json.loads((G / "labels" / (fam + ".json")).read_text(encoding="utf-8"))
        sets = [{r[2] for r in rows if r[0] == i} for i in range(3)]
        excl = not any(a & b for a, b in itertools.combinations(sets, 2))
        healthy_tv = all(r[6] == 1 for r in rows if r[0] != 2)
        prior = {r[7] for r in rows if r[0] != 2}
        tr = [r for sp in ("dev", "test") for r in rows if r[0] == 2 and r[1] == sp]
        seen = sum(r[7] in prior for r in tr)
        leak.append([fam, len(sets[0]), len(sets[1]), len(sets[2]), len(tr), seen, excl, healthy_tv])
    lk = pd.DataFrame(leak, columns=["family", "train", "val", "test", "test_flights", "W_seen_in_train_or_val", "units_mutually_exclusive", "train_val_healthy_only"])
    save(lk, "AUDIT_leakage_isolation.csv", STA)
    # age control corrected vs buggy on A4/full_zero/B5 (4 dev fams, common 3 seeds)
    D = G / "E8_final/e8_champions"
    age_rows = []
    for fam in DEV:
        rows = json.loads((G / "labels" / (fam + ".json")).read_text(encoding="utf-8"))
        # build ev info from labels in prepare order (dev,test) for test; va from dev healthy
        # use archived unit.csv age fields for buggy reference; recompute corrected from residuals
        tr = [r for sp in ("dev", "test") for r in rows if r[0] == 2 and r[1] == sp]
        va_n = sum(len(range(127, r[5], 60)) for r in rows if r[0] == 1)
        offset = va_n; info = {}
        for _, _, uid, cy, start, n, hs, ph, elapsed in tr:
            ends = np.arange(127, n, 60) + 1
            info.setdefault(uid, []).append((cy, hs, elapsed, ph, n, ends, slice(offset, offset + len(ends))))
            offset += len(ends)
        for method in ["A4_plusDQKS", "full_zero_withD", "B5_flagship_BAD_chronos2"]:
            buggy_time = []; buggy_partial = []; corr_partial = []; dual = 0; timeonly = []
            for seed in S3:
                tag = f"{fam}.{method}_s{seed}"
                e = np.load(D / (tag + ".res.npy")).astype(np.float64)
                if method.startswith("B5"):
                    e /= np.maximum(np.load(D / (tag + ".scale_b.npy")).astype(np.float64), 1e-4)
                sc = robust_score(e, np.arange(len(e)) < va_n)
                # per test unit cumulative hours proxy
                cum = {}
                for uid, fl in info.items():
                    allidx = np.concatenate([np.arange(s.start, s.stop) for _, _, _, _, _, _, s in fl])
                    cc = np.arange(len(allidx)) * 60.0 / 3600.0
                    for k, idx in enumerate(allidx): cum[idx] = cc[k]
                for uid, fl in info.items():
                    idxs = np.concatenate([np.arange(s.start, s.stop) for _, _, _, _, _, _, s in fl])
                    hsarr = np.concatenate([np.full(len(range(127, n, 60)), hs) for _, hs, _, _, n, _, _ in fl])
                    pharr = np.concatenate([np.full(len(range(127, n, 60)), ph) for _, _, ph, _, n, _, _ in fl])
                    cyarr = np.concatenate([np.full(len(range(127, n, 60)), cy) for cy, _, _, _, n, _, _ in fl])
                    hh = hsarr == 1; ea = (hsarr == 0) & (pharr < .1)
                    ch = np.array([cum[i] for i in idxs])
                    if hh.any() and ea.any():
                        timeonly.append(auc(ch[hh], ch[ea]))
                        sel = hh | ea
                        cov_buggy = np.column_stack([ch[sel], ch[sel] ** 2, cyarr[sel], cyarr[sel] ** 2])
                        ch_c = (ch - ch.mean()) / (ch.std() + 1e-9)
                        cov_corr = np.column_stack([ch[sel], ch_c[sel] ** 2, cyarr[sel], cyarr[sel] ** 2])
                        yv = (~hh[sel]).astype(float)
                        buggy_partial.append(partial_spearman(sc[idxs][sel], yv, cov_buggy, False))
                        corr_partial.append(partial_spearman(sc[idxs][sel], yv, cov_corr, True))
            age_rows.append([fam, method, np.nanmean(timeonly), np.nanmean(buggy_partial), np.nanmean(corr_partial)])
    ag = pd.DataFrame(age_rows, columns=["family", "method", "time_only_early_auc", "early_partial_spearman_BUGGY_rank", "early_partial_spearman_CORRECTED_centered"])
    save(ag, "AUDIT_age_negative_control_corrected.csv", STA)
    # rank collinearity demonstration
    x = np.arange(1, 51, dtype=float)
    rk_same = bool(np.array_equal(stats.rankdata(x), stats.rankdata(x ** 2)))
    xc = (x - x.mean()) / x.std(); rk_diff = bool(not np.array_equal(stats.rankdata(xc), stats.rankdata(xc ** 2)))
    SUM["age_leak"] = {"leakage_all_units_exclusive": bool(lk.units_mutually_exclusive.all()),
                       "leakage_train_val_healthy_only": bool(lk.train_val_healthy_only.all()),
                       "W_overlap_DS02": int(lk[lk.family == "DS02"].W_seen_in_train_or_val.iloc[0]),
                       "W_overlap_DS04": int(lk[lk.family == "DS04"].W_seen_in_train_or_val.iloc[0]),
                       "rank_collinearity_bug_confirmed": rk_same, "centered_quad_ranks_differ": rk_diff,
                       "time_only_early_auc_DS04_A4": float(ag[(ag.family == "DS04") & (ag.method == "A4_plusDQKS")].time_only_early_auc.iloc[0]),
                       "note": "机龄负对照：time-only AUC≈1证明标签时序有序(非模型利用机龄)；_partial_spearman对非负时间与其平方分别取秩产生重复列(共线)，二次项未被真正控制；修正为先中心化/标准化再加二次项。泄漏隔离：机组互斥+训练验证仅健康+W轨迹重叠单列(输入剖面重复非响应泄漏)。A4输入仅U/D/C_dyn/h_tokens，target仅进损失。"}
    print("age_leak done; rank_bug=", rk_same, "centered_differ=", rk_diff)

# ---------------- (3) statistics on available pairs ----------------
def stats_pair(cand_units, ref_units, fams, cand_name, ref_name, n_boot=2000, seed=42):
    """cand_units/ref_units: per (family,unit) seed-averaged metric frames. Returns dict + per-fam rows."""
    rng = np.random.default_rng(seed)
    metrics = ["dynerr", "err", "earlyauc_p1", "lateauc_p1", "fp100", "by10", "clean10"]
    lower_better = {"dynerr", "err", "fp100"}
    out_rows = []; boot = {m: [] for m in metrics}
    fam_deltas = {m: [] for m in metrics}
    for f in fams:
        c = cand_units[cand_units.family == f].set_index("unit")
        r = ref_units[ref_units.family == f].set_index("unit")
        common = sorted(set(c.index) & set(r.index))
        if not common: continue
        for m in metrics:
            d = (c.loc[common, m] - r.loc[common, m]).to_numpy(float)
            if m in lower_better: d = -d  # positive = candidate better
            fam_deltas[m].append(d.mean())
            out_rows.append([f, m, len(common), d.mean(), (d > 1e-12).sum(), (np.abs(d) <= 1e-12).sum(), (d < -1e-12).sum()])
            # unit-cluster bootstrap within family
            bs = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
            boot[m].append(bs)
    res = {}
    for m in metrics:
        if not fam_deltas[m]: continue
        eq = float(np.mean(fam_deltas[m]))  # 4-set equal weight of family-mean deltas
        # bootstrap: resample units within each family, then equal-weight families
        bb = np.mean([boot[m][i] for i in range(len(fam_deltas[m]))], 0) if False else None
        # combine per-family bootstrap draws equally
        arr = np.stack([boot[m][i] for i in range(len(fam_deltas[m]))], 1).mean(1)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        # dataset-level sign-flip (n=families) sensitivity
        fd = np.array(fam_deltas[m]); n = len(fd)
        if n <= 20:
            signs = 1. - 2. * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
            p = float((np.abs(signs @ fd / n) >= np.abs(fd.mean()) - 1e-15).sum() / len(signs))
        else:
            sg = rng.choice([-1., 1.], size=(10000, n)); p = float((np.abs(sg @ fd / n) >= np.abs(fd.mean()) - 1e-15).mean())
        res[m] = {"gain_4set_eq": eq, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_signflip_dataset": p,
                  "n_families": n, "direction": "candidate_better" if eq > 0 else ("ref_better" if eq < 0 else "tie")}
    df = pd.DataFrame(out_rows, columns=["family", "metric", "n_units", "gain_pos_cand_better", "win", "tie", "loss"])
    return res, df

def statistics():
    # A4 vs A3 same-stage E1 (3 seeds, 4 dev fams)
    e1 = pd.read_csv(G / "E1_attention_physics/e1_units.csv")
    e1u = e1.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    a4 = e1u[e1u.method == "A4_plusDQKS"]; a3 = e1u[e1u.method == "A3_plusDQK"]
    res_a3, df_a3 = stats_pair(a4, a3, DEV, "A4", "A3")
    save(df_a3, "STATS_E1_A4_vs_A3_per_family.csv", STA)
    # A4 vs full_zero / B5 E8 (common 3 seeds) exploratory
    e8c = pd.read_csv(G / "E8_final/e8_champions/e8_champions_units.csv")
    e8c3 = e8c[e8c.seed.isin(S3)]
    e8u = e8c3.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    a4e = e8u[e8u.method == "A4_plusDQKS"]
    stats_e8 = {}
    for ref in ["full_zero_withD", "B5_flagship_BAD_chronos2"]:
        rr = e8u[e8u.method == ref]
        res, df = stats_pair(a4e, rr, DEV, "A4", ref)
        save(df, f"STATS_E8_A4_vs_{ref}_per_family.csv", STA)
        stats_e8[ref] = res
    # Holm framework placeholder for the 7 main pairs (dynerr). Available now: A4 vs A3.
    main_pairs = [("A4", "R"), ("A4", "N"), ("A4", "M"), ("A4", "V"), ("A4", "K"), ("A4", "Q"), ("A4", "A3_same_stage")]
    avail = {"A4_vs_A3_same_stage": res_a3["dynerr"]}
    save(pd.DataFrame([{"pair": f"{a}_vs_{b}", "status": ("computed" if f"{a}_vs_{b}" == "A4_vs_A3_same_stage" else "PENDING_runner_new_arm"),
                        "dynerr_gain_4set_eq": (avail.get("A4_vs_A3_same_stage", {}).get("gain_4set_eq") if b == "A3_same_stage" else None)} for a, b in main_pairs]),
         "STATS_main7_pairs_status.csv", STA)
    SUM["stats"] = {"A4_vs_A3_E1_dynerr": res_a3.get("dynerr"), "A4_vs_A3_E1_lateauc_p1": res_a3.get("lateauc_p1"),
                    "A4_vs_full_zero_E8_dynerr": stats_e8["full_zero_withD"].get("dynerr"),
                    "A4_vs_B5_E8_dynerr": stats_e8["B5_flagship_BAD_chronos2"].get("dynerr"),
                    "main7_pending": ["A4_vs_R", "A4_vs_N", "A4_vs_M", "A4_vs_V", "A4_vs_K", "A4_vs_Q"],
                    "note": "主指标dynerr七对比较统一Holm(待新臂R/N/K/Q/V/M完成)；A4vsA3同阶段E1已算；A4vsfull_zero/B5为E8探索性。四开发集分别报+四集等权+机组聚类bootstrap CI+双侧符号翻转配对检验。禁种子/重叠窗当独立机组。"}
    print("stats done A4vsA3 dynerr=", res_a3.get("dynerr"))

if __name__ == "__main__":
    f01(); f03(); f06(); f08(); age_leak(); statistics()
    (STA / "SUMMARY_local.json").write_text(json.dumps(SUM, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n=== SUMMARY_local.json written ===")
    print(json.dumps(SUM, ensure_ascii=False, indent=2, default=str)[:3000])
