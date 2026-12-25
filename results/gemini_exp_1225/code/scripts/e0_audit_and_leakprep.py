"""e0_audit_and_leakprep.py — E0 存档复用审计 + X_v 泄漏警示演示文件制备（CPU）。

审计内容（逐子集，全部通过才允许 02 脚本复用存档残差）：
  1. prepared info 与 dyn_1360226/{fam}.npz info 逐位一致（全 N 行 6 列），meta info == info[ev]；
  2. prepared Y_raw == dyn Y 逐位一致；静态残差 res_sy[ev] vs dyn static.npy max|diff| <= 1e-5；
  3. 机组三分 == FROZEN_DEV_SPLITS（冻结协议）；训/验全健康、机组互斥；
  4. e8_1224 Yseq 端点 == Y_raw 逐位一致、全有限；e8stats ym/sy 与 prepared 一致；
     e8 残差 .npy/.orig.npy/.win.npy 形状/有限/SHA256 对 .sha256.json；config 窗数/机组一致；
  5. joint_1224 both 残差形状/有限，记录 SHA256（无原始 manifest，记录本次核验哈希）；
  6. multichannel 存档 c2：记录哈希 + 未掩码缺陷说明（ok=False，禁入 E0 主对比）。
泄漏演示制备：从源 h5 X_v_{sp} 按冻结窗口逻辑提取末端值，info 再生逐位核验后保存
  prepared/{fam}/LEAK_DEMO_ONLY_xv_end.npy（仅 E0 警示演示，严禁任何检测输入！）。
输出：e0_baselines/e0_archive_audit.json；exit 0 全过 / 1 有失败。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.build_labels import resolve_h5_path
from src.data.dataset import load_prepared
from src.data.schema import DECISION_STRIDE, FIRST_END_OFFSET, FROZEN_DEV_SPLITS, MVP4_FAMILIES


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(MVP4_FAMILIES))
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/data"))
    ap.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    ap.add_argument("--skip-leak-prep", action="store_true")
    args = ap.parse_args()

    import h5py

    out_dir = args.out_root / "e0_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    dyn = args.archive_root / "dyn_1360226"
    e8d = args.archive_root / "e8_1224"
    jd = args.archive_root / "joint_1224"
    mcd = args.archive_root / "multichannel_1224"

    report = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
              "purpose": "E0 archive reuse audit + leak-demo prep", "fams": {}}
    all_pass = True

    for fam in args.datasets:
        checks = {}
        arms = {}
        bundle = load_prepared(args.out_root / "prepared" / fam, load_sensors=True)
        meta = np.load(args.out_root / "prepared" / fam / "meta.npz", allow_pickle=True)
        info = bundle.info
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        n_ev = len(ev)

        # 1/2/3 与 dyn 冻结基础逐位对齐
        try:
            ar = np.load(dyn / f"{fam}.npz")
            dm = np.load(dyn / f"{fam}.meta.npz")
            checks["info_exact"] = bool(np.array_equal(info, ar["info"]))
            checks["meta_info_exact"] = bool(np.array_equal(info[ev], dm["info"]))
            checks["Y_exact"] = bool(np.array_equal(bundle.Y_raw if hasattr(bundle, "Y_raw") else np.load(args.out_root / "prepared" / fam / "Y_raw.npy"), ar["Y"]))
            static_diff = float(np.max(np.abs(bundle.res_sy[ev] - np.load(dyn / f"{fam}.static.npy"))))
            checks["static_res_max_diff"] = static_diff
            checks["static_res_ok"] = static_diff <= 1e-5
            # float32 原位归一化约定差异（dyn x-=center 保持 float32）
            xn32 = ar["X"].copy()
            xn32 -= dm["center"][None, :, None].astype(np.float32)
            xn32 /= dm["sd"][None, :, None].astype(np.float32)
            u_diff = float(np.max(np.abs(np.asarray(bundle.U) - xn32)))
            checks["U_f32_max_diff"] = u_diff
            checks["train_val_healthy"] = bool((info[np.r_[tr, va], 3] == 1).all())
            checks["units_disjoint"] = bool(
                set(info[tr, 1]).isdisjoint(set(info[va, 1]) | set(info[te, 1]))
                and set(info[va, 1]).isdisjoint(set(info[te, 1])))
            if fam in FROZEN_DEV_SPLITS:
                sp = FROZEN_DEV_SPLITS[fam]
                checks["frozen_splits"] = bool(
                    sorted(int(u) for u in np.unique(info[tr, 1])) == sorted(sp["train"])
                    and sorted(int(u) for u in np.unique(info[va, 1])) == sorted(sp["val"])
                    and sorted(int(u) for u in np.unique(info[te, 1])) == sorted(sp["test"]))
            base_ok = (checks["info_exact"] and checks["meta_info_exact"] and checks["Y_exact"]
                       and checks["static_res_ok"] and checks["train_val_healthy"]
                       and checks["units_disjoint"] and checks.get("frozen_splits", True))
        except Exception as e:
            checks["base_error"] = f"{type(e).__name__}: {e}"
            base_ok = False

        # 4. E8-Orig 存档
        e8_ok = True
        e8_details = {}
        try:
            yseq = np.load(e8d / f"{fam}.Yseq.npy", mmap_mode="r")
            checks["yseq_shape"] = list(yseq.shape)
            end_exact = bool(np.array_equal(np.asarray(yseq[:, :, -1]), np.load(args.out_root / "prepared" / fam / "Y_raw.npy")))
            checks["yseq_end_exact"] = end_exact
            checks["yseq_finite"] = bool(np.isfinite(np.asarray(yseq)).all())
            st8 = np.load(e8d / f"{fam}.e8stats.npz")
            # sy 约定差异：prepared sy=std+1e-8，e8stats sy=std（ym 完全一致）；容差 2e-8（相对<=4e-8，可忽略）
            checks["e8stats_ym_sy_close"] = bool(np.allclose(st8["ym"], meta["ym"], rtol=0, atol=1e-12)
                                                 and np.allclose(st8["sy"], meta["sy"], rtol=0, atol=2e-8))
            checks["e8stats_sy_max_diff"] = float(np.max(np.abs(st8["sy"] - meta["sy"])))
            if "stats_sha256" in st8:
                expect = str(st8["stats_sha256"])
                actual = sha256_arr(np.concatenate([st8["mx"], st8["sx"], st8["mw"], st8["sw"]]))
                checks["e8stats_sha256_match"] = (expect == actual)
            arms["cnn_ae_yseq"] = {"ok": bool(end_exact and checks["yseq_finite"] and checks["e8stats_ym_sy_close"]),
                                   "source": str(e8d / f"{fam}.Yseq.npy")}
            for seed in (42, 123, 789):
                tag = f"{fam}.e8_{seed}"
                cfg = json.load(open(e8d / f"{tag}.config.json"))
                hashes = json.load(open(e8d / f"{tag}.sha256.json"))
                ok_cfg = (cfg["n_train"] == len(tr) and cfg["n_val"] == len(va) and cfg["n_test"] == len(te)
                          and cfg["train_units"] == sorted(int(u) for u in np.unique(info[tr, 1]))
                          and cfg["val_units"] == sorted(int(u) for u in np.unique(info[va, 1]))
                          and cfg["test_units"] == sorted(int(u) for u in np.unique(info[te, 1])))
                ok_hash = True
                shapes = {}
                for suf, shp in [(".npy", (n_ev, 5)), (".orig.npy", (n_ev,)), (".win.npy", (n_ev, 5))]:
                    p = e8d / f"{tag}{suf}"
                    r = np.load(p)
                    shapes[suf] = list(r.shape)
                    ok_hash &= (r.shape == shp and bool(np.isfinite(r).all()))
                    if p.name in hashes:
                        ok_hash &= (sha256_file(p) == hashes[p.name])
                e8_details[tag] = {"config_ok": ok_cfg, "hash_shape_ok": ok_hash, "shapes": shapes}
                e8_ok &= ok_cfg and ok_hash
            arms["e8_ymap"] = {"ok": bool(e8_ok and base_ok), "source": str(e8d), "seeds": e8_details}
            arms["e8orig"] = {"ok": bool(e8_ok and base_ok), "source": str(e8d), "seeds": e8_details,
                              "note": "literal scalar tiled to 5 channels; robust/max degenerates to scalar"}
        except Exception as e:
            checks["e8_error"] = f"{type(e).__name__}: {e}"
            arms["e8_ymap"] = {"ok": False, "error": str(e)}
            arms["e8orig"] = {"ok": False, "error": str(e)}
            arms["cnn_ae_yseq"] = {"ok": False, "error": str(e)}
            e8_ok = False

        # 5. joint both 存档
        try:
            j_ok = True
            j_hashes = {}
            for seed in (42, 123, 789):
                p = jd / f"{fam}.both_{seed}.npy"
                r = np.load(p)
                ok = (r.shape == (n_ev, 5) and bool(np.isfinite(r).all()))
                j_ok &= ok
                j_hashes[p.name] = {"sha256": sha256_file(p), "shape_ok_finite": ok}
            arms["joint_both"] = {"ok": bool(j_ok and base_ok), "source": str(jd), "hashes": j_hashes,
                                  "note": "frozen E1 both (q+c, no D); alignment via dyn info/Y bitwise checks"}
        except Exception as e:
            arms["joint_both"] = {"ok": False, "error": str(e)}

        # 6. 存档 c2（未掩码缺陷，禁入主对比）
        c2_arch = {}
        for seed in (42, 123, 789):
            p = mcd / f"{fam}.c2_{seed}.npy"
            if p.exists():
                c2_arch[p.name] = {"sha256": sha256_file(p), "exists": True}
        arms["c2_archived_unmasked"] = {
            "ok": False, "files": c2_arch,
            "note": "EXCLUDED from E0 main comparison: mc_train.py c2 path did NOT apply per-target masking "
                    "(only arm=='c' masked); archived residuals contain target-response self lags (trivial copy). "
                    "E0 c2 uses e0_c2_masked.py corrected rerun.",
        }

        # 泄漏演示文件制备
        leak_ok = True
        if not args.skip_leak_prep:
            try:
                xv_file = args.out_root / "prepared" / fam / "LEAK_DEMO_ONLY_xv_end.npy"
                rows = json.load(open(args.out_root / "labels" / f"{fam}.json", encoding="utf-8"))
                h5_path = resolve_h5_path(fam, args.data_root)
                xv_list, info_re = [], []
                with h5py.File(h5_path, "r") as h:
                    for sp in ("dev", "test"):
                        xv = h[f"X_v_{sp}"][:]
                        for part, split, u, c, b, n, hs, ph, elapsed in rows:
                            if split != sp:
                                continue
                            ends = np.arange(b + FIRST_END_OFFSET, b + n, DECISION_STRIDE)
                            if len(ends) == 0:
                                continue
                            xv_list.append(xv[ends].astype(np.float32))
                            info_re.extend([part, u, c, hs, elapsed, int(j - b)] for j in ends)
                        del xv
                info_re = np.asarray(info_re, dtype=np.float64)
                leak_ok = bool(np.array_equal(info_re, info))
                checks["leak_info_regen_exact"] = leak_ok
                if leak_ok:
                    xv_end = np.vstack(xv_list)
                    np.save(xv_file, xv_end)
                    checks["leak_file"] = str(xv_file)
                    checks["leak_shape"] = list(xv_end.shape)
                    checks["leak_sha256"] = sha256_file(xv_file)
                    checks["leak_finite_cols"] = int(np.all(np.isfinite(xv_end), axis=0).sum())
            except Exception as e:
                checks["leak_error"] = f"{type(e).__name__}: {e}"
                leak_ok = False

        status = "PASS" if (base_ok and e8_ok and arms.get("joint_both", {}).get("ok", False)
                            and arms.get("cnn_ae_yseq", {}).get("ok", False) and leak_ok) else "FAIL"
        all_pass &= (status == "PASS")
        report["fams"][fam] = {"status": status, "checks": checks, "arms": arms,
                               "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
        print(f"[{fam}] {status} base={base_ok} e8={e8_ok} joint={arms.get('joint_both', {}).get('ok')} "
              f"yseq={arms.get('cnn_ae_yseq', {}).get('ok')} leak={leak_ok}", flush=True)

    report["all_pass"] = all_pass
    json.dump(report, open(out_dir / "e0_archive_audit.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("AUDIT_ALL_PASS" if all_pass else "AUDIT_HAS_FAILURES", flush=True)
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
