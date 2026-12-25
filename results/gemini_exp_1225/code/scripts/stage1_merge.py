"""stage1_merge.py — 从逐跑产物重建 E1/E2/E4 汇总 + E4 趋势/机龄评估pass + 发散核查。

并发调度后每个 (fam,arm,seed) 独立落盘 unit.csv/res.npy/scale_b.npy/.pt；本脚本：
  E1/E2：concat 逐跑 unit.csv → e{N}_units.csv，aggregate_seed_then_unit → summary；
  E4：同上 + tra_range_fp_audit；再对全部已存残差重算趋势套件(CMA/EWMA/CUSUM)与机龄负对照
      （纯评估，仅读 res.npy/scale_b.npy，无需重训）→ e4_trend_*/e4_age_controls.csv；
  发散核查：读 .pt meta.diverged，统计 E2/E4 发散次数（验收要求 0）。
输出 stage1_summary.json。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import load_prepared
from src.eval.audit_controls import run_age_negative_controls, tra_range_fp_audit
from src.eval.metrics import aggregate_seed_then_unit, robust_score
from src.eval.trend_detectors import evaluate_trend_suite

TREND_VARIANTS = ("D0_L1_no_hetero", "D1_hetero_only", "D3_hetero_ageHSIC")


def _rebuild(out_dir: Path, prefix: str):
    files = sorted(glob.glob(str(out_dir / "*_s*.unit.csv")))
    if not files:
        return None, None, 0
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out_dir / f"{prefix}_units.csv", index=False)
    agg = aggregate_seed_then_unit(df)
    agg.to_csv(out_dir / f"{prefix}_summary.csv", index=False)
    return df, agg, len(files)


def _diverged_count(out_dir: Path):
    n, total = 0, 0
    for pt in glob.glob(str(out_dir / "*_s*.pt")):
        try:
            meta = torch.load(pt, map_location="cpu", weights_only=False).get("meta", {})
            total += 1
            if meta.get("diverged", False):
                n += 1
        except Exception:
            pass
    return n, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "HPC", "HPTLPT"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    args = ap.parse_args()

    summary = {"datasets": args.datasets, "seeds": args.seeds, "experiments": {}}

    # E1
    d1 = args.out_root / "e1_attention_physics"
    df1, agg1, n1 = _rebuild(d1, "e1")
    div1, tot1 = _diverged_count(d1)
    summary["experiments"]["e1"] = {"unit_runs": n1, "diverged": div1, "weights": tot1}
    if agg1 is not None:
        print("=== E1 ===")
        print(agg1[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"]].round(4).to_string(index=False))

    # E2
    d2 = args.out_root / "e2_slow_fast"
    df2, agg2, n2 = _rebuild(d2, "e2")
    div2, tot2 = _diverged_count(d2)
    summary["experiments"]["e2"] = {"unit_runs": n2, "diverged": div2, "weights": tot2}
    if agg2 is not None:
        print("=== E2 ===")
        print(agg2[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "dyn_fp_share", "fp100", "by10"]].round(4).to_string(index=False))

    # E4 训练汇总
    d4 = args.out_root / "e4_hetero_trend"
    df4, agg4, n4 = _rebuild(d4, "e4")
    div4, tot4 = _diverged_count(d4)
    summary["experiments"]["e4"] = {"unit_runs": n4, "diverged": div4, "weights": tot4}
    if df4 is not None:
        tra_range_fp_audit(df4).to_csv(d4 / "e4_tra_fp_audit.csv", index=False)

    # E4 趋势 + 机龄评估pass（仅读残差）
    age_rows, trend_dfs = [], []
    if df4 is not None:
        for fam in args.datasets:
            bundle = load_prepared(args.out_root / "prepared" / fam)
            ev = np.r_[bundle.va_idx, bundle.te_idx]
            info_ev = bundle.info[ev]
            va_mask = info_ev[:, 0] == 1
            for vname in TREND_VARIANTS + ("D2_hetero_orth",):
                for seed in args.seeds:
                    tag = f"{fam}.{vname}_s{seed}"
                    rp = d4 / f"{tag}.res.npy"
                    if not rp.exists():
                        continue
                    res = np.load(rp)
                    sbp = d4 / f"{tag}.scale_b.npy"
                    sb = np.load(sbp) if sbp.exists() else None
                    scores = robust_score(res, va_mask, scale_b=sb)
                    age_rows.append(run_age_negative_controls(fam, f"{vname}_s{seed}", scores, info_ev, bundle.secs[ev]))
                    if vname in TREND_VARIANTS:
                        trend_dfs.append(evaluate_trend_suite(
                            fam, vname, seed, scores, res, info_ev, bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))
        if age_rows:
            pd.DataFrame(age_rows).to_csv(d4 / "e4_age_controls.csv", index=False)
        if trend_dfs:
            dt = pd.concat(trend_dfs, ignore_index=True)
            dt.to_csv(d4 / "e4_trend_units.csv", index=False)
            aggregate_seed_then_unit(dt).to_csv(d4 / "e4_trend_summary.csv", index=False)
        if agg4 is not None:
            print("=== E4 ===")
            print(agg4[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "dyn_fp_share", "fp100", "by10"]].round(4).to_string(index=False))
            print("=== E4 TRA 大极差误报归因 ===")
            print(tra_range_fp_audit(df4).round(4).to_string(index=False))

    summary["total_diverged"] = div1 + div2 + div4
    json.dump(summary, open(args.out_root / "stage1_summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("STAGE1_MERGE_DONE", json.dumps({k: v["unit_runs"] for k, v in summary["experiments"].items()}),
          "diverged=", summary["total_diverged"])


if __name__ == "__main__":
    main()
