"""实验脚本公共训练/预测/落盘工具。"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import GasPathDataset, PreparedBundle
from src.data.schema import ALL14_FAMILIES, MVP4_FAMILIES
from src.eval.metrics import evaluate_residuals_by_unit, robust_score
from src.eval.audit_controls import run_age_negative_controls
from src.utils.reproducibility import set_seed


def resolve_families(args_list: List[str]) -> List[str]:
    if len(args_list) == 1 and args_list[0].upper() == "ALL14":
        return list(ALL14_FAMILIES)
    if len(args_list) == 1 and args_list[0].upper() == "MVP4":
        return list(MVP4_FAMILIES)
    return list(args_list)


def get_device(prefer: str = "cuda") -> str:
    if prefer == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def select_val_subset(va_len: int, k: int = 1200, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(va_len, size=min(k, va_len), replace=False))


def save_run_outputs(
    run_dir: Path,
    fam: str,
    method: str,
    seed: int,
    bundle: PreparedBundle,
    pred_scaled_ev: Optional[np.ndarray] = None,
    scale_b_ev: Optional[np.ndarray] = None,
    state_dict: Optional[dict] = None,
    extra_meta: Optional[Dict[str, object]] = None,
    direct_res_ev: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """将验证+测试预测转换为 sy 归一残差、落盘权重与残差、计算逐机组双口径指标。

    direct_res_ev: 直接给定 sy 归一残差 (N_ev, 5)（用于重构式基线端点映射残差或
    已核验的冻结协议存档残差复用），此时 pred_scaled_ev 可为 None。
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    ev_idx = np.r_[bundle.va_idx, bundle.te_idx]
    if direct_res_ev is not None:
        res_ev = np.asarray(direct_res_ev, dtype=np.float32)
        assert res_ev.shape == (len(ev_idx), bundle.res_sy.shape[1]), f"{fam}/{method} 残差形状错误"
    else:
        assert pred_scaled_ev is not None
        res_ev = (bundle.res_sy[ev_idx] - pred_scaled_ev * bundle.scale[None, :]).astype(np.float32)
    assert np.isfinite(res_ev).all(), f"{fam}/{method}/s{seed} 残差含 NaN/Inf"

    tag = f"{fam}.{method}_s{seed}"
    np.save(run_dir / f"{tag}.res.npy", res_ev)
    if scale_b_ev is not None:
        np.save(run_dir / f"{tag}.scale_b.npy", scale_b_ev.astype(np.float32))
    if state_dict is not None:
        torch.save({"weights": state_dict, "meta": extra_meta or {}}, run_dir / f"{tag}.pt")

    df_unit = evaluate_residuals_by_unit(
        fam=fam,
        method=method,
        seed=seed,
        residuals=res_ev,
        info=bundle.info[ev_idx],
        dyn=bundle.dyn[ev_idx],
        secs=bundle.secs[ev_idx],
        half_early=bundle.half_early[ev_idx],
        scale_b=scale_b_ev,
    )
    scores = robust_score(res_ev, bundle.info[ev_idx, 0] == 1, scale_b=scale_b_ev)
    age_info = run_age_negative_controls(fam, method, scores, bundle.info[ev_idx], bundle.secs[ev_idx])
    df_unit["healthy_score_age_spearman"] = age_info["healthy_score_age_spearman"]
    df_unit["early_partial_spearman_given_age"] = age_info["early_partial_spearman_given_age"]
    df_unit["time_only_early_auc"] = age_info["time_only_early_auc"]
    df_unit["flight_only_early_auc"] = age_info["flight_only_early_auc"]
    df_unit["dual_matched_pair_count"] = age_info["dual_matched_pair_count"]
    df_unit.to_csv(run_dir / f"{tag}.unit.csv", index=False)
    return df_unit


def train_generic_head(
    model: nn.Module,
    tr_ds: GasPathDataset,
    va_sel_ds: GasPathDataset,
    ev_ds: GasPathDataset,
    forward_fn,
    loss_fn,
    device: str = "cuda",
    epochs: int = 12,
    batch_size: int = 384,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    grad_clip: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict, Dict[str, object]]:
    """通用确定性训练循环：固定健康验证子集选最优轮次，返回 (pred_ev, scale_b_ev, state, meta)。"""
    set_seed(seed)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    va_loader = DataLoader(va_sel_ds, batch_size=min(512, len(va_sel_ds)), shuffle=False, num_workers=0)
    ev_loader = DataLoader(ev_ds, batch_size=512, shuffle=False, num_workers=0)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    diverged = False

    for ep in range(epochs):
        model.train()
        for batch in tr_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = forward_fn(model, batch)
            loss = loss_fn(batch, out)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        if diverged:
            break
        sched.step()

        model.eval()
        val_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in va_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = forward_fn(model, batch)
                vloss = loss_fn(batch, out)
                if not torch.isfinite(vloss):
                    diverged = True
                    break
                val_sum += float(vloss.item()) * batch["target"].size(0)
                val_n += batch["target"].size(0)
        if diverged:
            break
        val_avg = val_sum / max(val_n, 1)
        if val_avg < best_val:
            best_val = val_avg
            best_ep = ep + 1
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    preds, scales = [], []
    has_scale = False
    with torch.no_grad():
        for batch in ev_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = forward_fn(model, batch)
            if isinstance(out, tuple):
                p = out[0]
                # 仅张量视为异方差尺度 b(c)；E1 等返回 (pred, aux_dict) 的辅助字典忽略
                sb = out[1] if len(out) > 1 and isinstance(out[1], torch.Tensor) else None
            else:
                p, sb = out, None
            preds.append(p.cpu().numpy())
            if sb is not None:
                has_scale = True
                scales.append(sb.cpu().numpy())
    pred_ev = np.vstack(preds).astype(np.float32)
    scale_ev = np.vstack(scales).astype(np.float32) if has_scale else None
    meta = {"best_epoch": best_ep, "best_val": best_val, "diverged": diverged, "n_params": sum(p.numel() for p in model.parameters())}
    return pred_ev, scale_ev, best_state, meta
