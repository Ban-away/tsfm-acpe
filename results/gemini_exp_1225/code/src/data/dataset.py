"""PyTorch Dataset 工具：全量/少样本分层/反事实稳态-瞬态配对/In-Context 健康记忆检索。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class PreparedBundle:
    fam: str
    U: np.ndarray            # (N, 4, 128) float32 标准化工况
    D: np.ndarray            # (N, 8, 64)  float16 亚 patch
    C_dyn: np.ndarray        # (N, 56)     float32 非对称驱动特征
    res_sy: np.ndarray       # (N, 5)      float32 静态残差（sy 归一）
    res_scaled: np.ndarray   # (N, 5)      float32 静态残差（scale 归一训练目标）
    scale: np.ndarray        # (5,)        float64
    sy: np.ndarray           # (5,)        float64
    info: np.ndarray         # (N, 6)      float64
    dyn: np.ndarray          # (N,)        bool
    secs: np.ndarray         # (N,)        float64
    half_early: np.ndarray   # (N,)        bool
    tr_idx: np.ndarray
    va_idx: np.ndarray
    te_idx: np.ndarray
    F_xs: Optional[np.ndarray] = None        # (N, 14, 8) float32
    T_eval_only: Optional[np.ndarray] = None # (N, 10) float32 仅评估用！


def load_prepared(fam_dir: Path, load_sensors: bool = False, load_t_eval: bool = False) -> PreparedBundle:
    meta = np.load(fam_dir / "meta.npz", allow_pickle=True)
    bundle = PreparedBundle(
        fam=str(meta["fam"]),
        U=np.load(fam_dir / "U.npy", mmap_mode="r"),
        D=np.load(fam_dir / "D_subpatch.npy", mmap_mode="r"),
        C_dyn=np.load(fam_dir / "C_dyn.npy", mmap_mode="r"),
        res_sy=np.load(fam_dir / "res_sy.npy"),
        res_scaled=np.load(fam_dir / "res_scaled.npy"),
        scale=meta["scale"].astype(np.float64),
        sy=meta["sy"].astype(np.float64),
        info=meta["info"].astype(np.float64),
        dyn=meta["dyn"].astype(bool),
        secs=meta["secs"].astype(np.float64),
        half_early=meta["half_early"].astype(bool),
        tr_idx=meta["tr_idx"].astype(np.int64),
        va_idx=meta["va_idx"].astype(np.int64),
        te_idx=meta["te_idx"].astype(np.int64),
    )
    if load_sensors and (fam_dir / "F_xs.npy").exists():
        bundle.F_xs = np.load(fam_dir / "F_xs.npy", mmap_mode="r")
    if load_t_eval and (fam_dir / "T_eval_only.npy").exists():
        bundle.T_eval_only = np.load(fam_dir / "T_eval_only.npy")
    return bundle


def subsample_train_indices(
    info: np.ndarray,
    tr_idx: np.ndarray,
    fraction: Optional[float] = None,
    flights_per_unit: Optional[int] = None,
    seed: int = 42,
) -> np.ndarray:
    """少样本/冷启动训练索引采样（支持比例抽样与每台机组前 K 个健康航班）。"""
    if flights_per_unit is not None:
        picked = []
        for u in np.unique(info[tr_idx, 1]):
            u_mask = tr_idx[info[tr_idx, 1] == u]
            cycs = sorted(np.unique(info[u_mask, 2]))[:flights_per_unit]
            picked.append(u_mask[np.isin(info[u_mask, 2], cycs)])
        return np.sort(np.concatenate(picked))
    if fraction is None or fraction >= 1.0:
        return tr_idx.copy()
    rng = np.random.default_rng(seed)
    k = max(64, int(round(len(tr_idx) * fraction)))
    return np.sort(rng.choice(tr_idx, size=min(k, len(tr_idx)), replace=False))


def compute_unit_age_norm(info: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """计算每个窗口在所属机组内的归一化累计运行时间（仅用于健康训练集 HSIC 去混淆正则）。"""
    age = np.zeros(len(info), dtype=np.float32)
    for u in np.unique(info[idx, 1]):
        m = idx[info[idx, 1] == u]
        # 用航班号 + 窗内偏移合成单调运行时间代理
        order = info[m, 2] * 1e5 + info[m, 5]
        lo, hi = float(order.min()), float(order.max())
        age[m] = ((order - lo) / max(hi - lo, 1.0)).astype(np.float32)
    return age


class GasPathDataset(Dataset):
    """统一训练/验证/测试 Dataset。严禁暴露 T_eval_only、hs、elapsed 至输入字典。"""

    def __init__(
        self,
        bundle: PreparedBundle,
        indices: np.ndarray,
        tsfm_tokens: Optional[np.ndarray] = None,
        tsfm_global: Optional[np.ndarray] = None,
        age_norm: Optional[np.ndarray] = None,
        return_sensors: bool = False,
    ) -> None:
        self.b = bundle
        self.idx = np.asarray(indices, dtype=np.int64)
        self.tsfm_tokens = tsfm_tokens
        self.tsfm_global = tsfm_global
        self.age_norm = age_norm
        self.return_sensors = return_sensors and (bundle.F_xs is not None)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        g = int(self.idx[i])
        item = {
            "U": torch.from_numpy(np.array(self.b.U[g], dtype=np.float32, copy=True)),
            "D": torch.from_numpy(np.array(self.b.D[g], dtype=np.float32, copy=True)),
            "C_dyn": torch.from_numpy(np.array(self.b.C_dyn[g], dtype=np.float32, copy=True)),
            "target": torch.from_numpy(np.array(self.b.res_scaled[g], dtype=np.float32, copy=True)),
        }
        if self.tsfm_tokens is not None:
            item["h_tokens"] = torch.from_numpy(np.array(self.tsfm_tokens[i], dtype=np.float32, copy=True))
        if self.tsfm_global is not None:
            item["h_global"] = torch.from_numpy(np.array(self.tsfm_global[i], dtype=np.float32, copy=True))
        if self.age_norm is not None:
            item["age"] = torch.tensor(float(self.age_norm[g]), dtype=torch.float32)
        if self.return_sensors and self.b.F_xs is not None:
            item["F_xs"] = torch.from_numpy(np.array(self.b.F_xs[g], dtype=np.float32, copy=True))
        return item
