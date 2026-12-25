"""e8_champions.py — E8冠军配置单(fam,seed)跑：A4+B5+full_zero_withD并列（gate1条件1）+CNN-AE+交互回归。
14子集×5种子由stage4_parallel编排。复用套件模型/训练协议（num_workers=0确定性，12ep BS384 lr3e-3）。
每方法逐跑落盘 {fam}.{method}_s{seed}.unit.csv/.res.npy 到 e8_champions/，skip-if-exists。
A4/B5/full_zero用chronos2 PCA-32缓存；CNN-AE用e8_1224 Yseq（端点==Y_raw已核验）；lagInteract闭式。
AGTF30不宣称旗舰优（如实汇总）。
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

from scripts._common import get_device, save_run_outputs, select_val_subset, train_generic_head
from src.data.dataset import GasPathDataset, load_prepared
from src.models.attention_physics import PhysicsCrossAttentionHead
from src.models.baselines import CNNAEBaseline, FullZeroAdapterBaseline
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache
from src.losses.physics_losses import PhysicsCompositeLoss

A4_CFG = dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=False)
CHAMP_METHODS = ["lagInteract_ridge", "full_zero_withD", "cnn_ae", "A4_plusDQKS", "B5_flagship_BAD_chronos2"]


class YseqDS(torch.utils.data.Dataset):
    def __init__(self, y, t, idx):
        self.y = np.asarray(y, np.float32); self.t = np.asarray(t, np.float32); self.idx = np.asarray(idx, np.int64)
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        g = int(self.idx[i])
        return {"Yseq": torch.from_numpy(self.y[g].copy()), "target": torch.from_numpy(self.t[g].copy())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 2024])
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--only-method", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = get_device(args.device)
    out_dir = args.out_root / "e8_champions"
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    methods = [args.only_method] if args.only_method else CHAMP_METHODS

    for fam in args.datasets:
        bundle = load_prepared(args.out_root / "prepared" / fam, load_sensors=True)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]; n_ev = len(ev)
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        def exists(m, s):
            return (out_dir / f"{fam}.{m}_s{s}.unit.csv").exists()

        # lagInteract 闭式（seed0确定）
        if "lagInteract_ridge" in methods:
            for s in seeds:
                if exists("lagInteract_ridge", s):
                    continue
                u_end = bundle.C_dyn[:, :4].astype(np.float64)
                lags = bundle.C_dyn[:, 4:32].astype(np.float64)
                z = np.column_stack([lags, *[lags * u_end[:, i:i+1] for i in range(4)]])
                m = z[tr]
                beta = np.linalg.solve(m.T @ m + 1e-3 * np.eye(m.shape[1]), m.T @ bundle.res_scaled[tr].astype(np.float64))
                pred = (z[ev] @ beta).astype(np.float32)
                save_run_outputs(out_dir, fam, "lagInteract_ridge", s, bundle, pred)
                print(f"done {fam}.lagInteract_ridge_s{s}", flush=True)

        need_tsfm = any(m in methods and not exists(m, s) for m in ["full_zero_withD", "A4_plusDQKS", "B5_flagship_BAD_chronos2"] for s in seeds)
        tok_all = glb_all = None
        if need_tsfm:
            adapter = UnifiedTSFMAdapter("chronos2", args.models_root, device=device)
            tok_all, glb_all = fit_pca_and_cache(adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / "chronos2", pca_dim=32, device=device)
            del adapter
        tr_ds = GasPathDataset(bundle, tr, None if tok_all is None else tok_all[tr], None if glb_all is None else glb_all[tr])
        va_ds = GasPathDataset(bundle, va_sel, None if tok_all is None else tok_all[va_sel], None if glb_all is None else glb_all[va_sel])
        ev_ds = GasPathDataset(bundle, ev, None if tok_all is None else tok_all[ev], None if glb_all is None else glb_all[ev])

        for s in seeds:
            if "full_zero_withD" in methods and not exists("full_zero_withD", s):
                net = FullZeroAdapterBaseline(tsfm_dim=32, use_subpatch_d=True)
                p, _, st, meta = train_generic_head(net, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda n, b: n(b["h_tokens"], b["C_dyn"][:, :32], b["D"].reshape(b["D"].size(0), 8, 64)),
                    loss_fn=lambda b, p: F.l1_loss(p, b["target"]), device=device, epochs=args.epochs, seed=s)
                save_run_outputs(out_dir, fam, "full_zero_withD", s, bundle, p, state_dict=st, extra_meta=meta)
                print(f"done {fam}.full_zero_withD_s{s}", flush=True)
            if "A4_plusDQKS" in methods and not exists("A4_plusDQKS", s):
                net = PhysicsCrossAttentionHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=bundle.C_dyn.shape[1], **A4_CFG)
                p, _, st, meta = train_generic_head(net, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda n, b: n(b["D"], b["C_dyn"], b["h_tokens"]),
                    loss_fn=lambda b, out: F.l1_loss(out[0], b["target"]), device=device, epochs=args.epochs, seed=s)
                save_run_outputs(out_dir, fam, "A4_plusDQKS", s, bundle, p[0] if isinstance(p, tuple) else p, state_dict=st, extra_meta=meta)
                print(f"done {fam}.A4_plusDQKS_s{s}", flush=True)
            if "B5_flagship_BAD_chronos2" in methods and not exists("B5_flagship_BAD_chronos2", s):
                net = SlowFastPhysicsTSFM(tsfm_global_dim=32, tsfm_token_dim=32, n_states=32, cdyn_dim=bundle.C_dyn.shape[1],
                                          fusion_mode="hypernet", use_phys_attn=True, use_hetero=True)
                loss_mod = PhysicsCompositeLoss(use_hetero=True, log_b_reg=0.01)
                p, b_ev, st, meta = train_generic_head(net, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda n, b: n(b["U"], b["D"], b["C_dyn"], b.get("h_tokens"), b.get("h_global")),
                    loss_fn=lambda b, out: loss_mod(b["target"], out[0], out[1]), device=device, epochs=args.epochs, seed=s)
                save_run_outputs(out_dir, fam, "B5_flagship_BAD_chronos2", s, bundle, p, scale_b_ev=b_ev, state_dict=st, extra_meta=meta)
                print(f"done {fam}.B5_flagship_BAD_chronos2_s{s}", flush=True)

        # CNN-AE（Yseq端点映射）
        if "cnn_ae" in methods and any(not exists("cnn_ae", s) for s in seeds):
            yseq = np.load(args.archive_root / "e8_1224" / f"{fam}.Yseq.npy")
            st8 = np.load(args.archive_root / "e8_1224" / f"{fam}.e8stats.npz")
            mx, sx = st8["mx"].astype(np.float64), st8["sx"].astype(np.float64)
            sy = bundle.sy.astype(np.float64)
            yseq_std = ((yseq.astype(np.float64) - mx[None, :, None]) / sx[None, :, None]).astype(np.float32)
            tr_y = YseqDS(yseq_std, bundle.res_scaled, tr); va_y = YseqDS(yseq_std, bundle.res_scaled, va_sel); ev_y = YseqDS(yseq_std, bundle.res_scaled, ev)
            for s in seeds:
                if exists("cnn_ae", s):
                    continue
                ae = CNNAEBaseline(n_channels=5, seq_len=128, latent_dim=64)
                recon, _, st, meta = train_generic_head(ae, tr_y, va_y, ev_y,
                    forward_fn=lambda net, b: net(b["Yseq"]), loss_fn=lambda b, p: F.l1_loss(p, b["Yseq"]),
                    device=device, epochs=args.epochs, seed=s)
                e_end = ((yseq_std[ev, :, -1].astype(np.float64) - recon[:, :, -1].astype(np.float64)) * (sx / sy)[None, :]).astype(np.float32)
                save_run_outputs(out_dir, fam, "cnn_ae", s, bundle, None, state_dict=st, extra_meta=meta, direct_res_ev=e_end)
                print(f"done {fam}.cnn_ae_s{s}", flush=True)
    print("E8_CHAMPIONS_DONE", flush=True)


if __name__ == "__main__":
    main()
