"""06_run_e4_hetero_and_trend.py — E4 方案 D 条件异方差 + 去混淆正则（训练阶段）。

高并发单跑调度：--only-arm / --only-seed / --partial-tag + skip-if-exists。
训练协议/种子/num_workers=0 确定性 loader 不变。趋势检测套件（CMA/EWMA/CUSUM）与
机龄负对照为纯评估（仅读残差），移至 stage1_merge.py 的 E4 评估pass统一重算，
避免训练进程被kill时丢失内存中的趋势/机龄副产物。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import get_device, resolve_families, save_run_outputs, select_val_subset, train_generic_head
from src.data.dataset import GasPathDataset, compute_unit_age_norm, load_prepared
from src.losses.physics_losses import PhysicsCompositeLoss
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache

VARIANTS = {
    "D0_L1_no_hetero": dict(use_hetero=False, hsic_age_w=0.0, hsic_sd_w=0.0),
    "D1_hetero_only": dict(use_hetero=True, hsic_age_w=0.0, hsic_sd_w=0.0),
    "D2_hetero_orth": dict(use_hetero=True, hsic_age_w=0.0, hsic_sd_w=0.05),
    "D3_hetero_ageHSIC": dict(use_hetero=True, hsic_age_w=0.10, hsic_sd_w=0.05),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--backbone", default="chronos2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only-arm", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--partial-tag", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e4_hetero_trend"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_dfs = []
    variants = {k: v for k, v in VARIANTS.items() if (args.only_arm is None or k == args.only_arm)}
    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    tag = args.partial_tag

    for fam in resolve_families(args.datasets):
        pending = [(v, s) for v in variants for s in seeds
                   if not (out_dir / f"{fam}.{v}_s{s}.unit.csv").exists()]
        if not pending:
            print(f"=== {fam}: all runs exist, skip ===", flush=True)
            continue
        bundle = load_prepared(args.out_root / "prepared" / fam)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]
        age_norm = compute_unit_age_norm(bundle.info, tr)

        adapter = UnifiedTSFMAdapter(args.backbone, args.models_root, device=device)
        tok_all, glb_all = fit_pca_and_cache(
            adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / args.backbone, pca_dim=32, device=device
        )
        del adapter
        tr_ds = GasPathDataset(bundle, tr, tok_all[tr], glb_all[tr], age_norm=age_norm)
        va_ds = GasPathDataset(bundle, va_sel, tok_all[va_sel], glb_all[va_sel], age_norm=age_norm)
        ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev], age_norm=age_norm)

        for vname, cfg in variants.items():
            loss_mod = PhysicsCompositeLoss(
                use_hetero=cfg["use_hetero"], log_b_reg=0.01,
                hsic_age_w=cfg["hsic_age_w"], hsic_static_dyn_w=cfg["hsic_sd_w"],
            )
            for seed in seeds:
                if (out_dir / f"{fam}.{vname}_s{seed}.unit.csv").exists():
                    print(f"skip {fam}.{vname}_s{seed}", flush=True)
                    continue
                model = SlowFastPhysicsTSFM(
                    tsfm_global_dim=32, tsfm_token_dim=32, n_states=32,
                    cdyn_dim=bundle.C_dyn.shape[1], fusion_mode="hypernet",
                    use_phys_attn=True, use_hetero=cfg["use_hetero"],
                )
                p_ev, b_ev, st, meta = train_generic_head(
                    model, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda n, b: n(b["U"], b["D"], b["C_dyn"], b["h_tokens"], b["h_global"]),
                    loss_fn=lambda b, out: loss_mod(
                        b["target"], out[0], out[1], out[2].get("s_last"), b["C_dyn"][:, :4], b.get("age")
                    ),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, vname, seed, bundle, p_ev, scale_b_ev=b_ev, state_dict=st, extra_meta=meta))
                print(f"done {fam}.{vname}_s{seed}", flush=True)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        suffix = f"_{tag}" if tag else ""
        df_all.to_csv(out_dir / f"e4_units{suffix}.csv", index=False)
    print(f"[E4{('-' + tag) if tag else ''}] new_runs={len(all_dfs)}", flush=True)


if __name__ == "__main__":
    main()
