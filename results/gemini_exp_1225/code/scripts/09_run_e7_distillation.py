"""09_run_e7_distillation.py — E7 方案 E：TSFM 教师 -> 轻量纯物理 LPV-SSM 学生三元蒸馏与延迟基准。"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import get_device, resolve_families, save_run_outputs, select_val_subset
from src.data.dataset import GasPathDataset, load_prepared, subsample_train_indices
from src.eval.metrics import aggregate_seed_then_unit
from src.models.distillation import DistillationLoss, LightweightStudentSSM, benchmark_inference
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache
from src.utils.reproducibility import set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--teacher-dir", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225/e2_slow_fast"))
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--backbone", default="chronos2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e7_distillation"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_dfs, bench_rows = [], []

    for fam in resolve_families(args.datasets):
        bundle = load_prepared(args.out_root / "prepared" / fam)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        adapter = UnifiedTSFMAdapter(args.backbone, args.models_root, device=device)
        tok_all, glb_all = fit_pca_and_cache(
            adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / args.backbone, pca_dim=32, device=device
        )
        del adapter

        for seed in args.seeds:
            ckpt = args.teacher_dir / f"{fam}.B5_flagship_BAD_{args.backbone}_s{seed}.pt"
            if not ckpt.exists():
                print(f"[SKIP] 缺少教师权重: {ckpt}")
                continue
            teacher = SlowFastPhysicsTSFM(
                tsfm_global_dim=32, tsfm_token_dim=32, n_states=32,
                cdyn_dim=bundle.C_dyn.shape[1], fusion_mode="hypernet", use_phys_attn=True, use_hetero=True,
            ).to(device).eval()
            teacher.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["weights"])
            for p in teacher.parameters():
                p.requires_grad_(False)

            tr_sub = subsample_train_indices(bundle.info, tr, fraction=args.fraction, seed=seed)
            tr_ds = GasPathDataset(bundle, tr_sub, tok_all[tr_sub], glb_all[tr_sub])
            va_ds = GasPathDataset(bundle, va_sel, tok_all[va_sel], glb_all[va_sel])
            ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev])

            for mode, alpha in [("student_no_kd", 0.0), ("student_with_kd", 0.5)]:
                set_seed(seed)
                student = LightweightStudentSSM(n_states=24, cdyn_dim=bundle.C_dyn.shape[1], teacher_state_dim=32).to(device)
                crit = DistillationLoss(alpha=alpha)
                opt = torch.optim.AdamW(student.parameters(), lr=3e-3, weight_decay=1e-3)
                tr_loader = DataLoader(tr_ds, batch_size=384, shuffle=True)
                va_loader = DataLoader(va_ds, batch_size=512, shuffle=False)
                ev_loader = DataLoader(ev_ds, batch_size=512, shuffle=False)

                best_val, best_st = float("inf"), copy.deepcopy(student.state_dict())
                for _ in range(args.epochs):
                    student.train()
                    for b in tr_loader:
                        b = {k: v.to(device) for k, v in b.items()}
                        with torch.no_grad():
                            pt, bt, aux_t = teacher(b["U"], b["D"], b["C_dyn"], b["h_tokens"], b["h_global"])
                        ps, bs, s_last = student(b["U"], b["C_dyn"])
                        loss = crit(b["target"], ps, bs, student.state_adapter(s_last), pt, bt, aux_t.get("s_last"))
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                        opt.step()
                    student.eval()
                    vs, vn = 0.0, 0
                    with torch.no_grad():
                        for b in va_loader:
                            b = {k: v.to(device) for k, v in b.items()}
                            ps, bs, _ = student(b["U"], b["C_dyn"])
                            vs += float(((b["target"] - ps).abs() / bs + torch.log(2.0 * bs)).sum().item())
                            vn += b["target"].numel()
                    if vs / max(vn, 1) < best_val:
                        best_val = vs / max(vn, 1)
                        best_st = copy.deepcopy(student.state_dict())

                student.load_state_dict(best_st)
                student.eval()
                preds, scales = [], []
                with torch.no_grad():
                    for b in ev_loader:
                        b = {k: v.to(device) for k, v in b.items()}
                        ps, bs, _ = student(b["U"], b["C_dyn"])
                        preds.append(ps.cpu().numpy())
                        scales.append(bs.cpu().numpy())
                df_u = save_run_outputs(
                    out_dir, fam, f"{mode}_f{int(args.fraction*100)}", seed, bundle,
                    np.vstack(preds), scale_b_ev=np.vstack(scales), state_dict=best_st,
                )
                all_dfs.append(df_u)

            # 测速基准（仅 seed[0] 跑一次）
            if seed == args.seeds[0]:
                u_s = torch.randn(64, 4, 128, device=device)
                c_s = torch.randn(64, bundle.C_dyn.shape[1], device=device)
                b_t = benchmark_inference(teacher, u_s, c_s, is_student=False)
                b_s = benchmark_inference(student, u_s, c_s, is_student=True)
                bench_rows.append({"family": fam, "role": "teacher_head_only", **b_t})
                bench_rows.append({"family": fam, "role": "student_ssm", **b_s})

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(out_dir / "e7_units.csv", index=False)
        aggregate_seed_then_unit(df_all).to_csv(out_dir / "e7_summary.csv", index=False)
    if bench_rows:
        pd.DataFrame(bench_rows).to_csv(out_dir / "e7_latency_benchmark.csv", index=False)
        print(pd.DataFrame(bench_rows).to_string(index=False))


if __name__ == "__main__":
    main()
