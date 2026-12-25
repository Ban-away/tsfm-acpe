"""自动航班级标签构建器（支持全部 14 子集，含 DS07）。

逐位对齐 role_pilot_0040422/{DS02,DS04,HPC,HPTLPT}.json 语义：
每条记录格式: [part(0train/1val/2test), split("dev"/"test"), unit, cycle, begin, length, hs, w_sha256, elapsed]
- 仅保留 length >= 128 航班；
- hs == 1 健康（elapsed = -1.0），hs == 0 退化；
- 退化航班 elapsed = (b + n/2 - onset) / (end - onset)（夹紧在 [0, 1]）；
- 若存在已有 JSON，可调用 verify_against_existing() 做逐位一致性校验。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .schema import CONTEXT_LENGTH, FROZEN_DEV_SPLITS, is_ncmapss


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def resolve_h5_path(fam: str, data_root: Path) -> Path:
    if is_ncmapss(fam):
        cands = sorted((data_root / "N-CMAPSS" / "data_set").glob(f"N-CMAPSS_{fam}*.h5"))
        if not cands:
            raise FileNotFoundError(f"未找到 N-CMAPSS {fam} h5 文件: {data_root}")
        return cands[0]
    p = data_root / "AGTF30" / f"AGTF30_{fam}.h5"
    if not p.exists():
        raise FileNotFoundError(f"未找到 AGTF30 {fam} h5 文件: {p}")
    return p


def choose_unit_splits(
    fam: str,
    dev_units: List[int],
    test_units: List[int],
    dev_fc_map: Optional[Dict[int, int]] = None,
) -> Tuple[set, set, set]:
    """确定 train/val/test 机组集合（冻结 4 集复用官方划分；其余按确定性规则划分）。"""
    if fam in FROZEN_DEV_SPLITS:
        sp = FROZEN_DEV_SPLITS[fam]
        return set(sp["train"]), set(sp["val"]), set(sp["test"])

    dev_sorted = sorted(int(u) for u in dev_units)
    if len(dev_sorted) < 2:
        raise ValueError(f"{fam} dev 机组数不足: {dev_sorted}")

    # AGTF30 其余 3 变体若 dev 机组数较大且提供飞行类，按 Fc 分层每类留出 3 台作验证
    if (not is_ncmapss(fam)) and dev_fc_map and len(dev_sorted) >= 30:
        by_fc: Dict[int, List[int]] = {}
        for u in dev_sorted:
            by_fc.setdefault(int(dev_fc_map[u]), []).append(u)
        val_set = set()
        for fc in sorted(by_fc):
            group = sorted(by_fc[fc])
            k_val = max(1, min(3, len(group) // 4))
            val_set.update(group[-k_val:])
        train_set = set(dev_sorted) - val_set
        return train_set, val_set, set(int(u) for u in test_units)

    # N-CMAPSS 预注册规则（与 t11 一致）：排序末位 dev 机组 -> val，其余 dev -> train，test -> test
    val_set = {dev_sorted[-1]}
    train_set = set(dev_sorted[:-1])
    return train_set, val_set, set(int(u) for u in test_units)


def build_flight_labels(
    fam: str,
    data_root: Path,
    min_flight_len: int = CONTEXT_LENGTH,
) -> List[list]:
    """从原始 HDF5 文件生成航班级 label 清单。"""
    import h5py

    h5_path = resolve_h5_path(fam, data_root)
    rows: List[list] = []

    with h5py.File(h5_path, "r") as h:
        dev_units = [int(u) for u in np.unique(h["A_dev"][:, 0])]
        test_units = [int(u) for u in np.unique(h["A_test"][:, 0])]
        dev_fc_map: Dict[int, int] = {}
        if not is_ncmapss(fam):
            a_dev = h["A_dev"][:]
            for u in dev_units:
                m = a_dev[:, 0] == u
                dev_fc_map[u] = int(a_dev[m, 2][0])

        train_set, val_set, test_set = choose_unit_splits(fam, dev_units, test_units, dev_fc_map)
        assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) and val_set.isdisjoint(test_set)

        for sp in ("dev", "test"):
            a = h[f"A_{sp}"][:]
            w = h[f"W_{sp}"][:]
            units = np.unique(a[:, 0]).astype(int)
            for u in units:
                if u in train_set:
                    part = 0
                elif u in val_set:
                    part = 1
                elif u in test_set:
                    part = 2
                else:
                    raise ValueError(f"{fam} unit {u} 未分配分区")

                uidx = np.flatnonzero(a[:, 0] == u)
                if uidx[-1] - uidx[0] + 1 != len(uidx):
                    raise ValueError(f"{fam} {sp} unit {u} 行不连续，拒绝生成标签")
                b0 = int(uidx[0])
                au = a[uidx]
                cyc = au[:, 1].astype(int)
                hs_arr = au[:, 3].astype(int)

                # 定位退化起止（全局行）
                deg_local = np.flatnonzero(hs_arr == 0)
                if len(deg_local) > 0:
                    onset_row = b0 + int(deg_local[0])
                    end_row = b0 + len(au)
                    span = max(end_row - onset_row, 1)
                else:
                    onset_row = -1
                    end_row = -1
                    span = 1

                # 切分航班（严格按 cycle 连续段）
                change = np.flatnonzero(np.diff(cyc) != 0) + 1
                seg_starts = np.r_[0, change]
                seg_ends = np.r_[change, len(cyc)]
                for s0, s1 in zip(seg_starts, seg_ends):
                    n = int(s1 - s0)
                    if n < min_flight_len:
                        continue
                    c = int(cyc[s0])
                    seg_hs = hs_arr[s0:s1]
                    if len(np.unique(seg_hs)) != 1:
                        # 若单航班内发生翻转，严格剔除混合航班或按起始健康位切分：与 role_pilot 对齐跳过混合航班
                        continue
                    hs = int(seg_hs[0])
                    # train/val 严格只保留健康航班
                    if part in (0, 1) and hs != 1:
                        continue
                    b = b0 + int(s0)
                    if hs == 1 or onset_row < 0:
                        elapsed = -1.0
                    else:
                        mid = b + n / 2.0
                        elapsed = float(np.clip((mid - onset_row) / span, 0.0, 1.0))
                    ph = _sha256_bytes(w[b : b + n])
                    rows.append([part, sp, int(u), c, b, n, hs, ph, elapsed])

    return rows


def verify_against_existing(generated: List[list], existing_json: Path, tol: float = 1e-9) -> Dict[str, object]:
    """与现有 role_pilot JSON 逐行核对字段与 elapsed 误差。"""
    ref = json.load(open(existing_json, "r", encoding="utf-8"))
    field_mismatch = 0
    max_elapsed_diff = 0.0
    if len(generated) != len(ref):
        return {
            "exact_match": False,
            "n_gen": len(generated),
            "n_ref": len(ref),
            "reason": "row_count_diff",
        }
    for g, r in zip(generated, ref):
        if g[:8] != r[:8]:
            field_mismatch += 1
        max_elapsed_diff = max(max_elapsed_diff, abs(float(g[8]) - float(r[8])))
    return {
        "exact_match": (field_mismatch == 0 and max_elapsed_diff <= tol),
        "n_rows": len(ref),
        "field_mismatch": field_mismatch,
        "max_elapsed_diff": max_elapsed_diff,
    }


def load_or_build_labels(
    fam: str,
    data_root: Path,
    out_labels_dir: Path,
    existing_labels_dir: Optional[Path] = None,
) -> Path:
    """优先复用已核实的 role_pilot JSON；不存在时自动构建并落盘。"""
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    target = out_labels_dir / f"{fam}.json"
    if target.exists():
        return target

    if existing_labels_dir is not None:
        cand = existing_labels_dir / f"{fam}.json"
        if cand.exists():
            data = json.load(open(cand, "r", encoding="utf-8"))
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            return target

    rows = build_flight_labels(fam, data_root)
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    return target
