"""08_run_e6_icl_and_transfer.py — E6 方案 F In-Context 健康记忆检索 + 跨子集/跨机型冷启动迁移。"""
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

from scripts._common import get_device, select_val_subset
from src.data.dataset import GasPathDataset, load_prepared
from src.eval.metrics import aggregate_seed_then_unit, evaluate_residuals_by_unit
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.icl_retriever import apply_unit_icl_correction
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache
from src.utils.reproducibility import set_seed


def _predict_with_model(model, ds, device):
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False)
    preds = []
    model.eval()
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            p, _, _ = model(b["U"], b["D"], b["C_dyn"], b.get("h_tokens"), b.get("h_global"))
            preds.append(p.cpu().numpy())
    return np.vstack(preds).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="DS02")
    ap.add_argument("--targets", nargs="+", default=["DS01", "DS03", "DS04", "DS05", "DS06", "DS07", "DS08a", "DS08c", "HPC", "HPTLPT"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--backbone", default="chronos2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--healthy-flights", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e6_icl_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_dir = args.out_root / "e2_slow_fast"
    all_dfs = []
    adapter = UnifiedTSFMAdapter(args.backbone, args.models_root, device=device)

    for tgt in args.targets:
        bundle = load_prepared(args.out_root / "prepared" / tgt)
        va, te = bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        tok_all, glb_all = fit_pca_and_cache(
            adapter, np.asarray(bundle.U), bundle.tr_idx, args.out_root / "cache" / tgt / args.backbone, pca_dim=32, device=device
        )
        ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev])
        va_m = bundle.info[ev, 0] == 1
        te_m = bundle.info[ev, 0] == 2

        for seed in args.seeds:
            ckpt = src_dir / f"{args.source}.B3_hyper_ssm_{args.backbone}_s{seed}.pt"
            if not ckpt.exists():
                print(f"[SKIP] 缺少源模型权重: {ckpt}")
                continue
            set_seed(seed)
            model = SlowFastPhysicsTSFM(
                tsfm_global_dim=32, tsfm_token_dim=32, n_states=32,
                cdyn_dim=bundle.C_dyn.shape[1], fusion_mode="hypernet", use_phys_attn=False, use_hetero=False,
            ).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["weights"])
            p_ev = _predict_with_model(model, ev_ds, device)
            res_raw = (bundle.res_sy[ev] - p_ev * bundle.scale[None, :]).astype(np.float32)

            # 1. 零样本直接迁移（无本机校准）
            all_dfs.append(evaluate_residuals_by_unit(tgt, f"zs_from_{args.source}", seed, res_raw, bundle.info[ev], bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))

            # 2. 随机健康航班检索负对照
            res_rnd, _ = apply_unit_icl_correction(
                res_raw, bundle.info[ev], bundle.C_dyn[ev], va_m, te_m,
                healthy_flights_per_unit=args.healthy_flights, top_k=args.top_k, random_control=True, seed=seed,
            )
            all_dfs.append(evaluate_residuals_by_unit(tgt, f"icl_random_ctrl_{args.source}", seed, res_rnd, bundle.info[ev], bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))

            # 3. 方案 F：相似工况 kNN In-Context 健康记忆零偏对齐
            res_icl, _ = apply_unit_icl_correction(
                res_raw, bundle.info[ev], bundle.C_dyn[ev], va_m, te_m,
                healthy_flights_per_unit=args.healthy_flights, top_k=args.top_k, random_control=False, seed=seed,
            )
            all_dfs.append(evaluate_residuals_by_unit(tgt, f"icl_knn_{args.source}", seed, res_icl, bundle.info[ev], bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]))

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(out_dir / "e6_units.csv", index=False)
        agg = aggregate_seed_then_unit(df_all)
        agg.to_csv(out_dir / "e6_summary.csv", index=False)
        print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "fp100", "by10", "clean10"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
