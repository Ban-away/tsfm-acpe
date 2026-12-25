"""10_run_full_14subset_and_stats.py — E8 全实验统一汇总、机组级 Holm 校正配对检验与 LaTeX 表导出。

E8增强：①聚合e8_champions逐跑→e8_champions_units.csv；②从e8_1224存档评估E8-Orig 14子集×5种子
残差→e8_orig_units.csv（e8_ymap端点映射+e8orig字面双口径）；③多对比机组级配对Holm（gate1条件1：
A4/B5/full_zero并列，B5 vs E8-Orig/CNN-AE/交互回归）；④age_negative_controls.csv机龄负对照；
⑤tra_range_fp_audit.csv大极差误报归因；⑥双口径P1/P2 LaTeX表；⑦SHA256SUMS。
机组为独立单元（先种子平均后机组配对），严禁滑窗伪重复。阴性如实。
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_prepared
from src.eval.audit_controls import tra_range_fp_audit
from src.eval.metrics import aggregate_seed_then_unit, evaluate_residuals_by_unit
from src.utils.reproducibility import sha256_file
from src.utils.stats_tests import compare_paired, holm_bonferroni

ALL14 = ["DS01", "DS02", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c", "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"]
SEEDS5 = [42, 123, 456, 789, 2024]


def _df_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    align = "l" + "r" * (len(cols) - 1)
    lines = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule",
             " & ".join(str(c).replace("_", "\\_") for c in cols) + " \\\\", "\\midrule"]
    for _, row in df.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v).replace("_", "\\_") for v in row.values]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def build_e8_champions_units(out_root: Path):
    d = out_root / "e8_champions"
    files = sorted(glob.glob(str(d / "*_s*.unit.csv")))
    if files:
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(d / "e8_champions_units.csv", index=False)
        return len(files)
    return 0


def build_e8_orig_units(out_root: Path, archive_root: Path, datasets, seeds):
    """从e8_1224存档残差评估E8-Orig（e8_ymap端点映射 + e8orig字面平铺5通道）。"""
    e8d = archive_root / "e8_1224"
    outd = out_root / "e8_orig_eval"
    outd.mkdir(parents=True, exist_ok=True)
    rows = []
    for fam in datasets:
        bundle = load_prepared(out_root / "prepared" / fam)
        ev = np.r_[bundle.va_idx, bundle.te_idx]
        info_ev = bundle.info[ev]
        for seed in seeds:
            tag = f"{fam}.e8_{seed}"
            rp = e8d / f"{tag}.npy"
            op = e8d / f"{tag}.orig.npy"
            if not rp.exists():
                continue
            e_end = np.load(rp)
            if e_end.shape != (len(ev), 5) or not np.isfinite(e_end).all():
                continue
            rows.append(evaluate_residuals_by_unit(fam, "e8_ymap", seed, e_end, info_ev, bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))
            if op.exists():
                orig = np.load(op)
                if orig.ndim == 1:
                    orig = np.tile(orig[:, None], (1, 5))
                if orig.shape == (len(ev), 5) and np.isfinite(orig).all():
                    rows.append(evaluate_residuals_by_unit(fam, "e8orig", seed, orig.astype(np.float32), info_ev, bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))
    if rows:
        df = pd.concat(rows, ignore_index=True)
        df.to_csv(outd / "e8_orig_units.csv", index=False)
        return len(rows)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    ap.add_argument("--export-latex", type=Path, default=None)
    ap.add_argument("--datasets", nargs="+", default=ALL14)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS5)
    ap.add_argument("--skip-e8orig-eval", action="store_true")
    args = ap.parse_args()

    nchamp = build_e8_champions_units(args.out_root)
    norig = 0 if args.skip_e8orig_eval else build_e8_orig_units(args.out_root, args.archive_root, args.datasets, args.seeds)
    print(f"E8 champions unit files={nchamp}, e8_orig eval rows={norig}", flush=True)

    unit_files = sorted(args.out_root.glob("e*/e*_units.csv"))
    if not unit_files:
        print("未发现任何 e*_units.csv")
        return
    df_all = pd.concat([pd.read_csv(f) for f in unit_files], ignore_index=True)
    agg_dir = args.out_root / "final_summary"
    agg_dir.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(agg_dir / "all_units_merged.csv", index=False)
    summary = aggregate_seed_then_unit(df_all)
    summary.to_csv(agg_dir / "summary_methods.csv", index=False)

    # 机龄负对照（全套5项，从残差独立重算E8主对比方法，补E3/E6归档缺口）
    from src.eval.audit_controls import run_age_negative_controls
    from src.eval.metrics import robust_score
    age_rows_full = []
    champ_methods = ["lagInteract_ridge", "full_zero_withD", "cnn_ae", "A4_plusDQKS", "B5_flagship_BAD_chronos2"]
    e8d = args.archive_root / "e8_1224"
    for fam in args.datasets:
        try:
            bundle = load_prepared(args.out_root / "prepared" / fam)
        except Exception:
            continue
        ev = np.r_[bundle.va_idx, bundle.te_idx]
        info_ev = bundle.info[ev]; va_mask = info_ev[:, 0] == 1
        specs = [(m, args.out_root / "e8_champions" / f"{fam}.{m}_s{seed}.res.npy",
                  args.out_root / "e8_champions" / f"{fam}.{m}_s{seed}.scale_b.npy")
                 for m in champ_methods for seed in args.seeds]
        specs += [("e8_ymap", e8d / f"{fam}.e8_{seed}.npy", None) for seed in args.seeds]
        specs += [("e8orig", e8d / f"{fam}.e8_{seed}.orig.npy", None) for seed in args.seeds]
        for method, rp, sbp in specs:
            if not rp.exists():
                continue
            res = np.load(rp)
            if res.ndim == 1:
                res = np.tile(res[:, None], (1, 5))
            if res.shape != (len(ev), 5) or not np.isfinite(res).all():
                continue
            sb = np.load(sbp) if (sbp is not None and sbp.exists()) else None
            scores = robust_score(res, va_mask, scale_b=sb)
            ai = run_age_negative_controls(fam, method, scores, info_ev, bundle.secs[ev])
            age_rows_full.append(ai)
    if age_rows_full:
        age_full = pd.DataFrame(age_rows_full).groupby(["family", "method"], as_index=False).mean(numeric_only=True)
        age_full.to_csv(agg_dir / "age_negative_controls.csv", index=False)
        print(f"机龄负对照全套5项（E8主对比从残差重算）: {len(age_full)} fam×method")
    else:
        age_cols = [c for c in ["time_only_early_auc", "flight_only_early_auc", "healthy_score_age_spearman", "early_partial_spearman_given_age", "dual_matched_pair_count"] if c in df_all.columns]
        if age_cols:
            df_all.groupby(["family", "method"], as_index=False)[age_cols].mean(numeric_only=True).to_csv(agg_dir / "age_negative_controls.csv", index=False)
    # TRA 大极差误报归因
    tra_range_fp_audit(df_all).to_csv(agg_dir / "tra_range_fp_audit.csv", index=False)

    # 多对比机组级配对 Holm（gate1条件1：A4/B5/full_zero并列；B5 vs E8-Orig/CNN-AE/交互回归）
    per_unit = df_all.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    metrics_cfg = [("dynerr", False), ("err", False), ("lateauc_p1", True), ("earlyauc_p1", True),
                   ("lateauc_p2", True), ("earlyauc_p2", True), ("fp100", False), ("by10", True), ("clean10", True)]
    pairs = [("A4_plusDQKS", "full_zero_withD"), ("B5_flagship_BAD_chronos2", "full_zero_withD"),
             ("A4_plusDQKS", "B5_flagship_BAD_chronos2"), ("B5_flagship_BAD_chronos2", "e8orig"),
             ("B5_flagship_BAD_chronos2", "e8_ymap"), ("B5_flagship_BAD_chronos2", "cnn_ae"),
             ("B5_flagship_BAD_chronos2", "lagInteract_ridge"), ("full_zero_withD", "e8orig")]
    stat_rows: List[dict] = []
    for cand, ref in pairs:
        cd = per_unit[per_unit.method == cand]; rd = per_unit[per_unit.method == ref]
        merged = pd.merge(cd, rd, on=["family", "unit"], suffixes=("_c", "_r"))
        if len(merged) == 0:
            continue
        for col, hib in metrics_cfg:
            if f"{col}_c" in merged and f"{col}_r" in merged:
                res = compare_paired(merged[f"{col}_c"].values, merged[f"{col}_r"].values, higher_is_better=hib)
                res.update({"metric": col, "cand": cand, "ref": ref})
                stat_rows.append(res)
    if stat_rows:
        df_stats = pd.DataFrame(stat_rows)
        # Holm 按 (cand,ref) 对比族校正
        df_stats["p_perm_holm"] = 1.0
        for (cand, ref), grp in df_stats.groupby(["cand", "ref"]):
            df_stats.loc[grp.index, "p_perm_holm"] = holm_bonferroni(grp["p_perm"].tolist())
        df_stats["sig_holm_0.05"] = df_stats["p_perm_holm"] < 0.05
        df_stats.to_csv(agg_dir / "stats_paired_holm.csv", index=False)
        print("=== 机组级配对检验（Holm-Bonferroni 校正，lateauc_p1） ===")
        show = df_stats[df_stats.metric == "lateauc_p1"][["cand", "ref", "n", "mean_gain", "ci_lo", "ci_hi", "p_perm_holm", "sig_holm_0.05", "w", "t", "l"]]
        print(show.round(5).to_string(index=False))
    else:
        print("[INFO] 无可用配对对比")

    # LaTeX
    if args.export_latex is not None:
        args.export_latex.mkdir(parents=True, exist_ok=True)
        keep = [c for c in ["family", "method", "dynerr", "err", "lateauc_p1", "earlyauc_p1", "lateauc_p2", "dyn_fp_share", "fp100", "by10", "clean10"] if c in summary.columns]
        (args.export_latex / "tab_main_summary.tex").write_text(_df_to_latex_booktabs(summary[keep], "全14子集主要方法对比汇总（先种子后机组等权，双口径P1/P2）", "tab:gemini-main"), encoding="utf-8")
        if stat_rows:
            skeep = [c for c in ["cand", "ref", "metric", "n", "mean_gain", "ci_lo", "ci_hi", "p_perm_holm", "sig_holm_0.05", "w", "t", "l"] if c in df_stats.columns]
            (args.export_latex / "tab_stats_holm.tex").write_text(_df_to_latex_booktabs(df_stats[skeep], "机组级配对检验Holm校正（W/T/L）", "tab:gemini-stats"), encoding="utf-8")
        if age_rows_full:
            (args.export_latex / "tab_age_controls.tex").write_text(_df_to_latex_booktabs(age_full, "机龄混淆负对照（time-only/flight-only/偏Spearman/受控配对，全套5项）", "tab:gemini-age"), encoding="utf-8")

    sha_lines = [f"{sha256_file(f)}  {f.name}" for f in sorted(agg_dir.glob("*.csv"))]
    (agg_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"汇总完成: {agg_dir} (methods={summary.method.nunique()}, families={summary.family.nunique()})")


if __name__ == "__main__":
    main()
