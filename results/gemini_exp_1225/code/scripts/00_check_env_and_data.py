"""00_check_env_and_data.py — 环境、Python 依赖、8 款 TSFM 权重与 14 子集 HDF5 完整性预检。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.build_labels import resolve_h5_path
from src.data.schema import ALL14_FAMILIES, AGTF30_REQ_XA_IDX, AGTF30_REQ_XA_NAME, RESP_NAMES, RESP_XS_IDX, XS_NAMES, is_ncmapss
from src.models.tsfm_backbones import probe_backbone_status
from src.utils.reproducibility import write_env_snapshot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/data"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    write_env_snapshot(args.out_root / "env_snapshot.json")

    print("=== 1. TSFM 骨干依赖与权重状态 ===")
    bk_status = probe_backbone_status(args.models_root)
    for k, v in bk_status.items():
        print(f"  {k:16s} -> {v['status']:15s} (pkg={v['pkg']}, path={v['path']})")

    print("\n=== 2. 14 子集 HDF5 文件与 Schema 检查 ===")
    ds_report = {}
    try:
        import h5py
    except ImportError:
        print("  [WARN] 未安装 h5py，跳过 HDF5 深度检查")
        h5py = None

    for fam in ALL14_FAMILIES:
        try:
            p = resolve_h5_path(fam, args.data_root)
            info = {"status": "FOUND", "path": str(p), "size_gb": round(p.stat().st_size / (1024 ** 3), 3)}
            if h5py is not None:
                with h5py.File(p, "r") as h:
                    xs_var = [v.decode() if isinstance(v, bytes) else str(v) for v in h["X_s_var"][:]]
                    w_var = [v.decode() if isinstance(v, bytes) else str(v) for v in h["W_var"][:]]
                    info["dev_rows"] = int(h["A_dev"].shape[0])
                    info["test_rows"] = int(h["A_test"].shape[0])
                    info["schema_ok"] = (xs_var == list(XS_NAMES) and [xs_var[i] for i in RESP_XS_IDX] == list(RESP_NAMES) and w_var == ["alt", "Mach", "TRA", "T2"])
                    if not is_ncmapss(fam):
                        xa_name = h["X_a_var"][AGTF30_REQ_XA_IDX]
                        xa_name = xa_name.decode() if isinstance(xa_name, bytes) else str(xa_name)
                        info["schema_ok"] = info["schema_ok"] and (xa_name == AGTF30_REQ_XA_NAME)
            ds_report[fam] = info
            print(f"  {fam:8s} -> {info['status']} ({info['size_gb']} GB, schema_ok={info.get('schema_ok')})")
        except FileNotFoundError as e:
            ds_report[fam] = {"status": "MISSING", "error": str(e)}
            print(f"  {fam:8s} -> MISSING")

    out_json = args.out_root / "preflight_report.json"
    json.dump({"backbones": bk_status, "datasets": ds_report}, open(out_json, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\n预检报告已保存: {out_json}")


if __name__ == "__main__":
    main()
