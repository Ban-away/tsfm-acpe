"""e5_merge.py — 重建 E5 汇总 + 数据效率曲线 + 预训练vs随机少样本机组级配对Holm检验（gate1条件2）。"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import aggregate_seed_then_unit
from src.utils.stats_tests import compare_paired, holm_bonferroni

BUDGETS = ["frac001", "frac005", "frac010", "frac025", "frac100", "flt1", "flt2", "flt5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "HPC", "HPTLPT"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    args = ap.parse_args()
    d = args.out_root / "e5_tsfm_zoo"
    files = sorted(glob.glob(str(d / "*_s*.unit.csv")))
    if not files:
        print("E5 no runs"); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(d / "e5_units.csv", index=False)
    agg = aggregate_seed_then_unit(df)
    agg.to_csv(d / "e5_summary.csv", index=False)
    print(f"E5 runs={len(files)} methods={df.method.nunique()}")

    # 数据效率曲线（dynerr / lateauc_p1 按 budget × kind）
    df["kind"] = df.method.str.split("__").str[0]
    df["budget"] = df.method.str.split("__").str[1]
    pu = df.groupby(["family", "kind", "budget", "unit"], as_index=False).mean(numeric_only=True)
    eff = pu.groupby(["family", "kind", "budget"], as_index=False).agg(dynerr=("dynerr", "mean"), lateauc_p1=("lateauc_p1", "mean"), earlyauc_p1=("earlyauc_p1", "mean"))
    eff.to_csv(d / "e5_data_efficiency.csv", index=False)
    print("=== Data Efficiency (chronos2 pretrain vs random vs controls, dynerr) ===")
    piv = eff.pivot_table(index=["family", "budget"], columns="kind", values="dynerr")
    show = [c for c in ["chronos2", "random_chronos2", "timesfm25", "lagMLP", "pureSSM"] if c in piv.columns]
    print(piv[show].round(5).to_string())

    # 预训练 vs 随机 机组级配对 Holm（lateauc higher-better, dynerr lower-better）
    rows = []
    for fam in args.datasets:
        for btag in BUDGETS:
            a = pu[(pu.family == fam) & (pu.kind == "chronos2") & (pu.budget == btag)].set_index("unit")
            b = pu[(pu.family == fam) & (pu.kind == "random_chronos2") & (pu.budget == btag)].set_index("unit")
            common = sorted(set(a.index) & set(b.index))
            if len(common) < 2:
                continue
            for metric, hib in [("lateauc_p1", True), ("dynerr", False)]:
                r = compare_paired(a.loc[common, metric].values, b.loc[common, metric].values, higher_is_better=hib)
                rows.append({"family": fam, "budget": btag, "metric": metric, "n_units": r["n"],
                             "mean_gain": r["mean_gain"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                             "p_wilcoxon": r["p_wilcoxon"], "p_perm": r["p_perm"], "w": r["w"], "t": r["t"], "l": r["l"]})
    if rows:
        hdf = pd.DataFrame(rows)
        hdf["p_holm"] = holm_bonferroni(hdf["p_wilcoxon"].tolist())
        hdf["sig_holm_0.05"] = hdf["p_holm"] < 0.05
        hdf.to_csv(d / "e5_pretrain_vs_random_holm.csv", index=False)
        print("=== Pretrain(chronos2) vs Random few-shot Holm (lateauc_p1) ===")
        print(hdf[hdf.metric == "lateauc_p1"][["family", "budget", "n_units", "mean_gain", "p_wilcoxon", "p_holm", "sig_holm_0.05", "w", "t", "l"]].round(4).to_string(index=False))
        nsig = int(hdf[(hdf.metric == "lateauc_p1") & hdf["sig_holm_0.05"]].shape[0])
        print(f"lateauc significant (Holm<.05) cells: {nsig}/{len(hdf[hdf.metric=='lateauc_p1'])}")
    json.dump({"runs": len(files), "methods": int(df.method.nunique())}, open(args.out_root / "e5_merge_status.json", "w"))
    print("E5_MERGE_DONE")


if __name__ == "__main__":
    main()
