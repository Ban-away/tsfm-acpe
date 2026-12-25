"""03_run_e1_attention_physics.py — E1 方案 A 注意力物理改造全因子逐步消融实验。

支持高并发单跑调度：--only-arm / --only-seed / --partial-tag + skip-if-exists
（已完成跑凭 {fam}.{arm}_s{seed}.unit.csv 存在自动跳过，零重做）。训练协议/种子/
num_workers=0 确定性 loader 完全不变；多进程并发由 stage1_parallel.py 编排。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import get_device, resolve_families, save_run_outputs, select_val_subset, train_generic_head
from src.data.dataset import GasPathDataset, load_prepared
from src.eval.metrics import aggregate_seed_then_unit
from src.models.attention_physics import PhysicsCrossAttentionHead
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache

# 逐步消融矩阵（从原简化版一路加到物理全开！）
ABLATION_ARMS = {
    "A0_base": dict(use_subpatch_d=False, use_multi_query=False, use_asym_kernel=False, use_signed_value=False, use_zero_gate=False),
    "A1_plusD": dict(use_subpatch_d=True, use_multi_query=False, use_asym_kernel=False, use_signed_value=False, use_zero_gate=False),
    "A2_plusDQ": dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=False, use_signed_value=False, use_zero_gate=False),
    "A3_plusDQK": dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=False, use_zero_gate=False),
    "A4_plusDQKS": dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=False),
    "A5_full_phys": dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=True),
    "A6_full_noTSFM": dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=True, use_tsfm=False),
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
    out_dir = args.out_root / "e1_attention_physics"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_dfs = []
    arms = {k: v for k, v in ABLATION_ARMS.items() if (args.only_arm is None or k == args.only_arm)}
    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    tag = args.partial_tag

    for fam in resolve_families(args.datasets):
        # 全部已完成则跳过该子集（避免无谓加载骨干）
        pending = [(a, s) for a in arms for s in seeds
                   if not (out_dir / f"{fam}.{a}_s{s}.unit.csv").exists()]
        if not pending:
            print(f"=== {fam}: all runs exist, skip ===", flush=True)
            continue
        bundle = load_prepared(args.out_root / "prepared" / fam)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        adapter = UnifiedTSFMAdapter(args.backbone, args.models_root, device=device)
        tok_all, glb_all = fit_pca_and_cache(
            adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / args.backbone, pca_dim=32, device=device
        )
        del adapter
        tr_ds = GasPathDataset(bundle, tr, tsfm_tokens=tok_all[tr], tsfm_global=glb_all[tr])
        va_ds = GasPathDataset(bundle, va_sel, tsfm_tokens=tok_all[va_sel], tsfm_global=glb_all[va_sel])
        ev_ds = GasPathDataset(bundle, ev, tsfm_tokens=tok_all[ev], tsfm_global=glb_all[ev])

        for arm_name, cfg in arms.items():
            for seed in seeds:
                if (out_dir / f"{fam}.{arm_name}_s{seed}.unit.csv").exists():
                    print(f"skip {fam}.{arm_name}_s{seed}", flush=True)
                    continue
                model = PhysicsCrossAttentionHead(
                    in_tsfm_dim=tok_all.shape[-1],
                    d_model=128, n_heads=4, cdyn_dim=bundle.C_dyn.shape[1],
                    **cfg,
                )
                # 稳态零点硬断言
                if cfg.get("use_zero_gate", False):
                    model.eval()
                    with torch.no_grad():
                        z_out, _ = model(torch.zeros(4, 8, 64), torch.zeros(4, bundle.C_dyn.shape[1]), torch.zeros(4, 4, tok_all.shape[2], tok_all.shape[3]))
                        assert z_out.abs().max().item() < 1e-5, f"{arm_name} 稳态零点断言失败: {z_out.abs().max().item()}"

                p_ev, _, st, meta = train_generic_head(
                    model, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda net, b: net(b["D"], b["C_dyn"], b["h_tokens"]),
                    loss_fn=lambda b, out: F.l1_loss(out[0], b["target"]),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, arm_name, seed, bundle, p_ev, state_dict=st, extra_meta=meta))
                print(f"done {fam}.{arm_name}_s{seed}", flush=True)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        suffix = f"_{tag}" if tag else ""
        df_all.to_csv(out_dir / f"e1_units{suffix}.csv", index=False)
        agg = aggregate_seed_then_unit(df_all)
        agg.to_csv(out_dir / f"e1_summary{suffix}.csv", index=False)
        if not tag:
            print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100", "by10"]].round(4).to_string(index=False))
    print(f"[E1{('-' + tag) if tag else ''}] new_runs={len(all_dfs)}", flush=True)


if __name__ == "__main__":
    main()
