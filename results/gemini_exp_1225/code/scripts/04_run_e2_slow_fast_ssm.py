"""04_run_e2_slow_fast_ssm.py — E2 方案 B 主推旗舰架构：慢流 TSFM 超网络 × 快流 LPV-SSM。

支持高并发单跑调度：--only-arm / --only-seed / --partial-tag + skip-if-exists。
训练协议/种子/num_workers=0 确定性 loader 不变；多进程并发由 stage1_parallel.py 编排。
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
from src.data.dataset import GasPathDataset, load_prepared
from src.eval.metrics import aggregate_seed_then_unit
from src.losses.physics_losses import PhysicsCompositeLoss
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache

ARMS = {
    "B0_pure_lpv_ssm": dict(fusion_mode="none", use_phys_attn=False, use_hetero=False, bk="none"),
    "B1_random_hyper_ssm": dict(fusion_mode="hypernet", use_phys_attn=False, use_hetero=False, bk="random_chronos2"),
    "B2_concat_ssm": dict(fusion_mode="concat", use_phys_attn=False, use_hetero=False, bk="main"),
    "B3_hyper_ssm": dict(fusion_mode="hypernet", use_phys_attn=False, use_hetero=False, bk="main"),
    "B4_hyper_ssm_attn": dict(fusion_mode="hypernet", use_phys_attn=True, use_hetero=False, bk="main"),
    "B5_flagship_BAD": dict(fusion_mode="hypernet", use_phys_attn=True, use_hetero=True, bk="main"),
}


def _method_tag(arm_name, cfg, backbone):
    return f"{arm_name}_{backbone}" if cfg["bk"] == "main" else arm_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--backbone", default="chronos2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-states", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only-arm", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--partial-tag", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e2_slow_fast"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_dfs = []
    arms = {k: v for k, v in ARMS.items() if (args.only_arm is None or k == args.only_arm)}
    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    tag = args.partial_tag

    for fam in resolve_families(args.datasets):
        pending = [(a, s) for a, c in arms.items() for s in seeds
                   if not (out_dir / f"{fam}.{_method_tag(a, c, args.backbone)}_s{s}.unit.csv").exists()]
        if not pending:
            print(f"=== {fam}: all runs exist, skip ===", flush=True)
            continue
        bundle = load_prepared(args.out_root / "prepared" / fam)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        # 仅加载待跑臂实际需要的骨干缓存
        needed = set()
        for a, _s in pending:
            bk = arms[a]["bk"]
            if bk == "main":
                needed.add(args.backbone)
            elif bk != "none":
                needed.add(bk)
        cache_map = {}
        for bk_name in sorted(needed):
            adapter = UnifiedTSFMAdapter(bk_name, args.models_root, device=device)
            tok_all, glb_all = fit_pca_and_cache(
                adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / bk_name, pca_dim=32, device=device
            )
            cache_map[bk_name] = (tok_all, glb_all)
            del adapter

        for arm_name, cfg in arms.items():
            method_tag = _method_tag(arm_name, cfg, args.backbone)
            bk_key = args.backbone if cfg["bk"] == "main" else (cfg["bk"] if cfg["bk"] != "none" else None)
            tok_all, glb_all = cache_map[bk_key] if bk_key is not None else (None, None)
            tr_ds = GasPathDataset(bundle, tr, None if tok_all is None else tok_all[tr], None if glb_all is None else glb_all[tr])
            va_ds = GasPathDataset(bundle, va_sel, None if tok_all is None else tok_all[va_sel], None if glb_all is None else glb_all[va_sel])
            ev_ds = GasPathDataset(bundle, ev, None if tok_all is None else tok_all[ev], None if glb_all is None else glb_all[ev])
            d_g = 32 if glb_all is not None else 1
            d_t = 32 if tok_all is not None else 1
            loss_mod = PhysicsCompositeLoss(use_hetero=cfg["use_hetero"], log_b_reg=0.01)

            for seed in seeds:
                if (out_dir / f"{fam}.{method_tag}_s{seed}.unit.csv").exists():
                    print(f"skip {fam}.{method_tag}_s{seed}", flush=True)
                    continue
                model = SlowFastPhysicsTSFM(
                    tsfm_global_dim=d_g, tsfm_token_dim=d_t,
                    n_states=args.n_states, cdyn_dim=bundle.C_dyn.shape[1],
                    fusion_mode=cfg["fusion_mode"],
                    use_phys_attn=cfg["use_phys_attn"],
                    use_hetero=cfg["use_hetero"],
                )
                p_ev, b_ev, st, meta = train_generic_head(
                    model, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda n, b: n(b["U"], b["D"], b["C_dyn"], b.get("h_tokens"), b.get("h_global")),
                    loss_fn=lambda b, out: loss_mod(b["target"], out[0], out[1]),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, method_tag, seed, bundle, p_ev, scale_b_ev=b_ev, state_dict=st, extra_meta=meta))
                print(f"done {fam}.{method_tag}_s{seed}", flush=True)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        suffix = f"_{tag}" if tag else ""
        df_all.to_csv(out_dir / f"e2_units{suffix}.csv", index=False)
        agg = aggregate_seed_then_unit(df_all)
        agg.to_csv(out_dir / f"e2_summary{suffix}.csv", index=False)
        if not tag:
            print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "dyn_fp_share", "fp100", "by10"]].round(4).to_string(index=False))
    print(f"[E2{('-' + tag) if tag else ''}] new_runs={len(all_dfs)}", flush=True)


if __name__ == "__main__":
    main()
