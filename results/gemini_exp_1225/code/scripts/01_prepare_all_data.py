"""01_prepare_all_data.py — 为全部 14 子集构建 labels + 无泄漏窗口 + 双精度基准 + D/C_dyn/F_xs。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import resolve_families
from src.data.build_labels import load_or_build_labels, verify_against_existing, build_flight_labels
from src.data.prepare_windows import prepare_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/data"))
    ap.add_argument("--existing-labels", type=Path, default=Path("/root/autodl-tmp/role_pilot_0040422"))
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--include-sensors", action="store_true", help="提取 14 路物理传感器 8 点特征 F_xs（供 E0-c2 与 E3 气路图）")
    ap.add_argument("--include-leak-xv-demo", action="store_true", help="仅导出 X_v 末端用于 E0 泄漏警示演示（严禁其余实验使用）")
    ap.add_argument("--verify-ds04", action="store_true", help="强制验证自动标签构建器与 DS04.json 逐位一致")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fams = resolve_families(args.datasets)
    labels_dir = args.out_root / "labels"

    if args.verify_ds04 and (args.existing_labels / "DS04.json").exists():
        gen = build_flight_labels("DS04", args.data_root)
        res = verify_against_existing(gen, args.existing_labels / "DS04.json")
        print("DS04 标签构建器校验:", res)
        assert res["exact_match"], f"DS04 标签不一致: {res}"

    for fam in fams:
        lab_path = load_or_build_labels(fam, args.data_root, labels_dir, args.existing_labels)
        fam_dir = prepare_dataset(
            fam=fam,
            data_root=args.data_root,
            labels_json=lab_path,
            out_dir=args.out_root,
            include_sensors=args.include_sensors,
            include_leak_xv_demo=args.include_leak_xv_demo,
            overwrite=args.overwrite,
        )
        print(f"[READY] {fam} -> {fam_dir}", flush=True)


if __name__ == "__main__":
    main()
