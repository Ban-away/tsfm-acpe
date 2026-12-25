"""e3_merge.py — 从逐跑产物重建 E3 汇总 + 部件定位表。"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import aggregate_seed_then_unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "DS08a", "DS08c", "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    args = ap.parse_args()
    d = args.out_root / "e3_graph"
    files = sorted(glob.glob(str(d / "*_s*.unit.csv")))
    if not files:
        print("E3 no runs"); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(d / "e3_units.csv", index=False)
    agg = aggregate_seed_then_unit(df)
    agg.to_csv(d / "e3_summary.csv", index=False)
    locs = []
    for lf in sorted(glob.glob(str(d / "*_s*.loc.json"))):
        locs.append(json.load(open(lf)))
    if locs:
        dl = pd.DataFrame(locs)
        dl.to_csv(d / "e3_localization.csv", index=False)
        print("=== E3 部件级定位 Top1/Top3（仅评估读T10） ===")
        print(dl.groupby(["family", "method"])[["top1", "top3"]].mean().round(4).to_string())
    print("=== E3 summary ===")
    print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100"]].round(4).to_string(index=False))
    print(f"E3_MERGE_DONE runs={len(files)}")


if __name__ == "__main__":
    main()
