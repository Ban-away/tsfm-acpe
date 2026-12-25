"""e0_merge_and_accept.py — 合并 E0 多卡分片、验收检查、独立复算与 SHA256 归档（CPU）。

验收（对齐任务契约与 04 运行手册 Stage1 门控①）：
  A1 full_zero_noD dynerr 相对 full_zero_withD 明显上升（逐子集 ratio>1，均值>=1.2 为强）；
  A2 c2（修复掩码）相对同输入 Ridge/MLP 的净增益（如实报告符号，阴性不粉饰）；
  A3 e8orig 字面 + e8_ymap 映射双口径齐全；
  A4 X_v 泄漏警示早期 AUC（仅演示）；
  A5 14 方法 × 4 子集覆盖（神经臂 3 种子）；
  A6 failed_tasks 如实汇总；
  A7 独立复算：从归档残差 .npy 重算 dynerr/lateauc/fp100 与 unit csv 比对（rtol<=1e-6）。
输出：e0_units.csv / e0_summary.csv / e0_xv_leak_demo_FORBIDDEN.csv / failed_tasks.csv /
  e0_acceptance_table.csv / e0_gate_report.json / SHA256SUMS.txt。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_prepared
from src.eval.metrics import aggregate_seed_then_unit, evaluate_residuals_by_unit

EXPECTED_METHODS = [
    "static_poly3", "lagInteract_ridge", "c2_same_input_ridge", "c2_same_input_mlp",
    "lagMLP_cdyn", "dilatedTCN_1Hz", "full_zero_withD", "full_zero_noD",
    "cnn_ae", "cnn_ae_orig", "e8orig", "e8_ymap", "joint_both", "c2",
]
NEURAL_METHODS = {"c2_same_input_mlp", "lagMLP_cdyn", "dilatedTCN_1Hz", "full_zero_withD",
                  "full_zero_noD", "cnn_ae", "cnn_ae_orig", "e8orig", "e8_ymap", "joint_both", "c2"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "HPC", "HPTLPT"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    args = ap.parse_args()
    out_dir = args.out_root / "e0_baselines"

    unit_files = sorted(out_dir.glob("e0_units_*.csv"))
    assert unit_files, "无分片结果"
    df = pd.concat([pd.read_csv(f) for f in unit_files], ignore_index=True)
    df.to_csv(out_dir / "e0_units.csv", index=False)
    agg = aggregate_seed_then_unit(df)
    agg.to_csv(out_dir / "e0_summary.csv", index=False)

    leak_files = sorted(out_dir.glob("e0_xv_leak_*.csv"))
    leak = pd.concat([pd.read_csv(f) for f in leak_files], ignore_index=True) if leak_files else pd.DataFrame()
    if len(leak):
        leak.to_csv(out_dir / "e0_xv_leak_demo_FORBIDDEN.csv", index=False)
    fail_files = sorted(out_dir.glob("failed_tasks_*.csv"))
    fails = pd.concat([pd.read_csv(f) for f in fail_files if f.name != "failed_tasks.csv"], ignore_index=True) if fail_files else pd.DataFrame()
    c2_fail = out_dir / "c2_masked" / "failed_tasks_c2m.csv"
    if c2_fail.exists():
        cf = pd.read_csv(c2_fail)
        if len(cf):
            fails = pd.concat([fails, cf], ignore_index=True)
    fails.to_csv(out_dir / "failed_tasks.csv", index=False)

    gate = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "checks": {}}
    piv = agg.pivot_table(index="family", columns="method", values=["err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"])

    # A1 亚 patch D 消融
    a1 = {}
    a1_pass = True
    for fam in args.datasets:
        try:
            wd = float(piv.loc[fam, ("dynerr", "full_zero_withD")])
            nd = float(piv.loc[fam, ("dynerr", "full_zero_noD")])
            ratio = nd / wd if wd > 0 else float("inf")
            a1[fam] = {"dynerr_withD": wd, "dynerr_noD": nd, "ratio_noD_over_withD": ratio, "increased": nd > wd}
            a1_pass &= (nd > wd)
        except Exception as e:
            a1[fam] = {"error": str(e)}
            a1_pass = False
    ratios = [v["ratio_noD_over_withD"] for v in a1.values() if "ratio_noD_over_withD" in v and np.isfinite(v["ratio_noD_over_withD"])]
    gate["checks"]["A1_subpatch_D_ablation"] = {
        "pass": bool(a1_pass), "strong_mean_ratio_ge_1.2": bool(ratios and np.mean(ratios) >= 1.2),
        "mean_ratio": float(np.mean(ratios)) if ratios else None, "per_family": a1,
        "criterion": "full_zero_noD dynerr > full_zero_withD dynerr on every family (亚 patch 败因实锤)",
    }

    # A2 c2 净增益（修复掩码 vs 同输入 Ridge/MLP）
    a2 = {}
    a2_complete = True
    for fam in args.datasets:
        try:
            row = {}
            for m in ["c2", "c2_same_input_ridge", "c2_same_input_mlp"]:
                row[m] = {"err": float(piv.loc[fam, ("err", m)]), "dynerr": float(piv.loc[fam, ("dynerr", m)]),
                          "lateauc_p1": float(piv.loc[fam, ("lateauc_p1", m)])}
            row["net_gain_err_vs_ridge"] = row["c2_same_input_ridge"]["err"] - row["c2"]["err"]
            row["net_gain_err_vs_mlp"] = row["c2_same_input_mlp"]["err"] - row["c2"]["err"]
            row["net_gain_dynerr_vs_ridge"] = row["c2_same_input_ridge"]["dynerr"] - row["c2"]["dynerr"]
            row["net_gain_dynerr_vs_mlp"] = row["c2_same_input_mlp"]["dynerr"] - row["c2"]["dynerr"]
            row["net_gain_lateauc_vs_ridge"] = row["c2"]["lateauc_p1"] - row["c2_same_input_ridge"]["lateauc_p1"]
            row["net_gain_lateauc_vs_mlp"] = row["c2"]["lateauc_p1"] - row["c2_same_input_mlp"]["lateauc_p1"]
            a2[fam] = row
        except Exception as e:
            a2[fam] = {"error": str(e)}
            a2_complete = False
    gate["checks"]["A2_c2_net_gain"] = {
        "pass": bool(a2_complete), "per_family": a2,
        "criterion": "comparison computed for every family; positive net_gain = c2 better; negative reported honestly (no fabrication)",
        "note": "c2 = masking-fixed rerun; archived unmasked c2 excluded (trivial-copy soft target)",
    }

    # A3 e8 双口径
    a3 = {}
    a3_pass = True
    for fam in args.datasets:
        try:
            a3[fam] = {"e8orig_err": float(piv.loc[fam, ("err", "e8orig")]),
                       "e8_ymap_err": float(piv.loc[fam, ("err", "e8_ymap")]),
                       "e8orig_lateauc": float(piv.loc[fam, ("lateauc_p1", "e8orig")]),
                       "e8_ymap_lateauc": float(piv.loc[fam, ("lateauc_p1", "e8_ymap")])}
        except Exception as e:
            a3[fam] = {"error": str(e)}
            a3_pass = False
    gate["checks"]["A3_e8_dual_reporting"] = {"pass": bool(a3_pass), "per_family": a3}

    # A4 泄漏警示
    a4 = {"pass": bool(len(leak)), "rows": leak.to_dict(orient="records") if len(leak) else [],
          "note": "X_v early AUC demo ONLY; X_v forbidden as detector input"}
    gate["checks"]["A4_xv_leak_warning"] = a4

    # A5 覆盖
    a5 = {}
    a5_pass = True
    for fam in args.datasets:
        sub = df[df.family == fam]
        missing = []
        for m in EXPECTED_METHODS:
            ms = sub[sub.method == m]
            if len(ms) == 0:
                missing.append(m)
            elif m in NEURAL_METHODS:
                seeds = sorted(ms.seed.unique().tolist())
                if seeds != sorted(args.seeds):
                    missing.append(f"{m}:seeds{seeds}")
        a5[fam] = {"missing": missing, "n_unit_rows": int(len(sub))}
        a5_pass &= (not missing)
    gate["checks"]["A5_coverage"] = {"pass": bool(a5_pass), "per_family": a5}

    # A6 失败
    gate["checks"]["A6_failed_tasks"] = {"n_failed": int(len(fails)), "rows": fails.to_dict(orient="records") if len(fails) else []}

    # A7 独立复算（每子集 full_zero_withD seed42 + e8_ymap seed42）
    a7 = {}
    a7_pass = True
    for fam in args.datasets:
        try:
            bundle = load_prepared(args.out_root / "prepared" / fam)
            ev = np.r_[bundle.va_idx, bundle.te_idx]
            info_ev = bundle.info[ev]
            for m in ["full_zero_withD", "e8_ymap"]:
                seed = args.seeds[0]
                rp = out_dir / f"{fam}.{m}_s{seed}.res.npy"
                res = np.load(rp)
                re_df = evaluate_residuals_by_unit(fam, m, seed, res, info_ev, bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev])
                orig = df[(df.family == fam) & (df.method == m) & (df.seed == seed)].set_index("unit")
                max_diff = 0.0
                for _, r in re_df.iterrows():
                    o = orig.loc[int(r["unit"])]
                    for col in ["err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100"]:
                        a, b = float(r[col]), float(o[col])
                        if np.isfinite(a) and np.isfinite(b):
                            denom = max(abs(a), abs(b), 1e-12)
                            max_diff = max(max_diff, abs(a - b) / denom)
                ok = max_diff <= 1e-6
                a7[f"{fam}/{m}"] = {"max_rel_diff": max_diff, "ok": ok}
                a7_pass &= ok
        except Exception as e:
            a7[fam] = {"error": f"{type(e).__name__}: {e}"}
            a7_pass = False
    gate["checks"]["A7_independent_recompute"] = {"pass": bool(a7_pass), "detail": a7, "rtol": 1e-6}

    gate["all_pass"] = bool(a1_pass and a2_complete and a3_pass and a5_pass and a7_pass)
    gate["failed_count"] = int(len(fails))
    json.dump(gate, open(out_dir / "e0_gate_report.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)

    cols = ["family", "method", "err", "dynerr", "lowerr", "lateauc_p1", "earlyauc_p1", "lateauc_p2", "earlyauc_p2",
            "fp100", "by10", "clean10", "dyn_fp_share", "time_only_early_auc", "healthy_score_age_spearman", "early_partial_spearman_given_age"]
    cols = [c for c in cols if c in agg.columns]
    agg[cols].round(6).to_csv(out_dir / "e0_acceptance_table.csv", index=False)

    # SHA256SUMS（全部产物，排除自身与 markers）
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt" and "markers" not in p.parts:
            lines.append(f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(agg[[c for c in ["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"] if c in agg.columns]].round(4).to_string(index=False))
    print("\nGATE:", json.dumps({k: v.get("pass") for k, v in gate["checks"].items()}, ensure_ascii=False))
    print("ALL_PASS" if gate["all_pass"] else "GATE_HAS_FAILURES", f"failed={len(fails)} sha256_lines={len(lines)}")
    sys.exit(0 if gate["all_pass"] else 2)


if __name__ == "__main__":
    main()
