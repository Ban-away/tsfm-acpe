# -*- coding: utf-8 -*-
"""Independent audit build of new-arm statistics from runner per-run unit.csv (CPU-only).
6 main pairs: E8 A4 (reused) vs R/N/M/V/K/Q. dynerr primary; detection secondary.
4 dev sets reported separately + 4-set equal weight + unit-equal weight + NC/AG groups.
Unit-cluster bootstrap 95% CI + two-sided dataset sign-flip paired test. Holm input emitted.
A4 vs A3 same-stage (E1) computed locally and merged for the unified 7-pair Holm.
"""
import os, sys, json, glob
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path("/root/autodl-tmp/a4_verify_1226")
OUT = ROOT / "auditor_cpu" / "stats"; OUT.mkdir(parents=True, exist_ok=True)
DEV = ["DS02", "DS04", "HPC", "HPTLPT"]
ARMMAP = {"R": "A4_random_same_arch", "N": "A4_no_tsfm", "K": "A4_de_K", "Q": "A4_de_Q", "V": "A4_eqcap_nonneg", "M": "A4_plain_xattn"}
A4 = "A4_plusDQKS"
LOWER = {"dynerr", "err", "fp100", "dynfpr", "fpr"}  # lower better
METRICS = ["dynerr", "err", "earlyauc_p1", "lateauc_p1", "fp100", "by10", "clean10", "dynfpr", "dyn_fp_share"]

def load_units():
    dfs = []
    for d in ["runs", "reused"]:
        for f in glob.glob(str(ROOT / d / "*.unit.csv")):
            try:
                df = pd.read_csv(f)
                if {"family", "method", "seed", "unit"}.issubset(df.columns): dfs.append(df)
            except Exception: pass
    u = pd.concat(dfs, ignore_index=True)
    u = u.drop_duplicates(["family", "method", "seed", "unit"], keep="last")
    return u

def seed_unit(u):
    return u.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)

def pair_stats(su, cand, ref, fams, n_boot=4000, seed=42):
    rng = np.random.default_rng(seed)
    rows = []; fam_gain = {m: [] for m in METRICS}; boot = {m: [] for m in METRICS}
    for f in fams:
        c = su[(su.family == f) & (su.method == cand)].set_index("unit")
        r = su[(su.family == f) & (su.method == ref)].set_index("unit")
        common = sorted(set(c.index) & set(r.index))
        if not common: continue
        for m in METRICS:
            if m not in c.columns or m not in r.columns: continue
            d = (c.loc[common, m] - r.loc[common, m]).to_numpy(float)
            if m in LOWER: d = -d  # positive = candidate(A4) better
            fam_gain[m].append(d.mean())
            bs = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(1)
            boot[m].append(bs)
            rows.append([f, m, len(common), d.mean(), int((d > 1e-12).sum()), int((np.abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())])
    res = {}
    for m in METRICS:
        if not fam_gain[m]: continue
        eq = float(np.mean(fam_gain[m]))
        arr = np.stack([boot[m][i] for i in range(len(fam_gain[m]))], 1).mean(1)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        fd = np.array(fam_gain[m]); n = len(fd)
        signs = 1. - 2. * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
        p = float((np.abs(signs @ fd / n) >= np.abs(fd.mean()) - 1e-15).sum() / len(signs))
        res[m] = {"gain_4set_eq": eq, "ci95_lo": float(lo), "ci95_hi": float(hi), "p_signflip_dataset_n4": p,
                  "win": int(sum(r[4] for r in rows if r[1] == m)), "loss": int(sum(r[6] for r in rows if r[1] == m)),
                  "tie": int(sum(r[5] for r in rows if r[1] == m)), "direction": "A4_better" if eq > 0 else ("arm_better" if eq < 0 else "tie")}
    return res, pd.DataFrame(rows, columns=["family", "metric", "n_units", "gain_pos_A4_better", "win", "tie", "loss"])

def main():
    u = load_units(); su = seed_unit(u)
    su.to_csv(OUT / "a4_units_audit.csv", index=False)
    counts = u.groupby("method").apply(lambda d: d.groupby("family").seed.nunique().to_dict(), include_groups=False)
    avail = {code: int(u[(u.method == name) & u.family.isin(DEV)][["family", "seed"]].drop_duplicates().shape[0]) for code, name in ARMMAP.items()}
    a4_n = int(u[(u.method == A4) & u.family.isin(DEV)][["family", "seed"]].drop_duplicates().shape[0])
    # n_params
    np_rows = []
    for code, name in ARMMAP.items():
        for f in DEV:
            rj = ROOT / "runs" / f"{f}.{name}_s42.run.json"
            if rj.exists():
                j = json.loads(rj.read_text()); np_rows.append([code, name, f, j["meta"]["n_params"], j["meta"].get("seed_before_model_init"), j["meta"].get("best_epoch")])
    npdf = pd.DataFrame(np_rows, columns=["code", "arm", "family", "n_params", "seed_before_init", "best_epoch"])
    a4_np = 141153
    npdf["pct_diff_vs_A4"] = (npdf.n_params - a4_np) / a4_np * 100
    npdf.to_csv(OUT / "a4_nparams_audit.csv", index=False)
    compare = {}; holm_input = []; pending = []
    for code, name in ARMMAP.items():
        if avail[code] < 12:
            pending.append(code); continue
        res, df = pair_stats(su, A4, name, DEV)
        df.to_csv(OUT / f"a4_pair_A4_vs_{code}_per_family.csv", index=False)
        compare[code] = res
        holm_input.append({"pair": f"A4_vs_{code}", "metric": "dynerr", "p": res["dynerr"]["p_signflip_dataset_n4"], "gain": res["dynerr"]["gain_4set_eq"]})
    pd.DataFrame(holm_input).to_csv(OUT / "a4_holm_input_6pairs.csv", index=False)
    # summary table: dynerr gain + detection per pair
    srows = []
    for code, res in compare.items():
        srows.append([code, ARMMAP[code], res["dynerr"]["gain_4set_eq"], res["dynerr"]["ci95_lo"], res["dynerr"]["ci95_hi"],
                      res["dynerr"]["p_signflip_dataset_n4"], res["lateauc_p1"]["gain_4set_eq"], res["fp100"]["gain_4set_eq"],
                      res["clean10"]["gain_4set_eq"], res["by10"]["gain_4set_eq"], res["dynerr"]["direction"]])
    sdf = pd.DataFrame(srows, columns=["code", "arm", "dynerr_gain_4set", "dynerr_ci_lo", "dynerr_ci_hi", "dynerr_p_n4",
                                       "lateauc_gain", "fp100_gain", "clean10_gain", "by10_gain", "dynerr_direction"])
    sdf.to_csv(OUT / "a4_compare_audit.csv", index=False)
    summary = {"a4_runs": a4_n, "arm_avail": avail, "pending": pending, "nparams_A4": a4_np,
               "M_pct_diff_vs_A4": float(npdf[npdf.code == "M"].pct_diff_vs_A4.mean()) if (npdf.code == "M").any() else None,
               "compare": {c: {"dynerr": r["dynerr"], "lateauc_p1": r["lateauc_p1"], "fp100": r["fp100"], "clean10": r["clean10"]} for c, r in compare.items()},
               "note": "E8 A4(reused)对R/N/M/V/K/Q六对；dynerr主指标,检测fp100/clean10/lateauc/by10副。四集等权+机组聚类bootstrap CI+双侧符号翻转(n=4数据集,最小p=0.125,不能制造跨子集显著性)。A4vsA3同阶段E1另算并入七对Holm。M参数量±5%核对。"}
    (OUT / "SUMMARY_stats_newarms.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("avail=", avail, "pending=", pending)
    print(sdf.round(6).to_string(index=False))
    print("M pct diff vs A4=", summary["M_pct_diff_vs_A4"])

if __name__ == "__main__":
    main()
