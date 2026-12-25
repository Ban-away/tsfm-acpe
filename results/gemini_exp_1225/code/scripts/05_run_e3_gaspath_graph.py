"""05_run_e3_gaspath_graph.py — E3 方案 C 气路站位有向因果图注意力 + 部件级异常定位验证。

高并发单跑调度：--only-mode / --only-seed / --partial-tag + skip-if-exists + 逐跑落盘
（{fam}.{mode}_s{seed}.unit.csv / .loc.json），支持 stage3_parallel.py 多进程并行与断点续跑。
训练协议/种子/num_workers=0 确定性 loader 不变。T10 真值仅评估阶段读（部件定位）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import get_device, resolve_families, select_val_subset
from src.data.dataset import GasPathDataset, load_prepared
from src.data.schema import RESP_XS_IDX
from src.eval.metrics import aggregate_seed_then_unit, evaluate_component_localization, evaluate_residuals_by_unit
from src.losses.physics_losses import thermo_consistency_loss
from src.models.gaspath_graph import GasPathCausalGraphModel, extract_cond_8feat
from src.utils.reproducibility import set_seed

GRAPH_MODES = [
    ("C0_full_with_proxy", "full_with_proxy", False),
    ("C1_full_no_proxy", "full_no_proxy", False),
    ("C2_random_matched", "random_matched", False),
    ("C3_strict_dag", "strict_dag", False),
    ("C4_strict_dag_thermo", "strict_dag", True),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["DS02", "DS04", "DS08a", "DS08c", "HPC", "HPT", "HPTLPT", "LPCHPC", "ALL"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--out-subdir", default="e3_graph")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only-mode", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--partial-tag", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / args.out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m for m in GRAPH_MODES if (args.only_mode is None or m[0] == args.only_mode)]
    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    tag = args.partial_tag
    all_dfs, loc_rows = [], []

    for fam in resolve_families(args.datasets):
        pending = [(m[0], s) for m in modes for s in seeds if not (out_dir / f"{fam}.{m[0]}_s{s}.unit.csv").exists()]
        if not pending:
            print(f"=== {fam}: all exist, skip ===", flush=True)
            continue
        bundle = load_prepared(args.out_root / "prepared" / fam, load_sensors=True, load_t_eval=True)
        if bundle.F_xs is None:
            print(f"[SKIP] {fam} 缺少 F_xs.npy", flush=True)
            continue
        meta_npz = np.load(args.out_root / "prepared" / fam / "meta.npz", allow_pickle=True)
        extra_pairs = [tuple(x) for x in meta_npz["proxy_pairs"].tolist()] if "proxy_pairs" in meta_npz else []
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        tr_loader = torch.utils.data.DataLoader(GasPathDataset(bundle, tr, return_sensors=True), batch_size=384, shuffle=True)
        va_loader = torch.utils.data.DataLoader(GasPathDataset(bundle, va_sel, return_sensors=True), batch_size=512, shuffle=False)
        ev_loader = torch.utils.data.DataLoader(GasPathDataset(bundle, ev, return_sensors=True), batch_size=512, shuffle=False)

        for mname, mode, use_thermo in modes:
            for seed in seeds:
                if (out_dir / f"{fam}.{mname}_s{seed}.unit.csv").exists():
                    print(f"skip {fam}.{mname}_s{seed}", flush=True)
                    continue
                set_seed(seed)
                model = GasPathCausalGraphModel(fam=fam, mode=mode, extra_proxy_pairs=extra_pairs, rng_seed=seed).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
                best_val, best_state = float("inf"), None
                for ep in range(args.epochs):
                    model.train()
                    for b in tr_loader:
                        u, f_xs = b["U"].to(device), b["F_xs"].to(device)
                        f_c = extract_cond_8feat(u)
                        tgt = f_xs[:, :, 0]
                        opt.zero_grad(set_to_none=True)
                        pred, _ = model(f_c, f_xs)
                        loss = thermo_consistency_loss(pred, tgt) if use_thermo else F.l1_loss(pred, tgt)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    model.eval()
                    vs, vn = 0.0, 0
                    with torch.no_grad():
                        for b in va_loader:
                            u, f_xs = b["U"].to(device), b["F_xs"].to(device)
                            pred, _ = model(extract_cond_8feat(u), f_xs)
                            tgt = f_xs[:, :, 0]
                            vs += float(F.l1_loss(pred, tgt, reduction="sum").item())
                            vn += tgt.numel()
                    if vs / max(vn, 1) < best_val:
                        best_val = vs / max(vn, 1)
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                model.load_state_dict(best_state)
                model.eval()
                errs_14 = []
                with torch.no_grad():
                    for b in ev_loader:
                        u, f_xs = b["U"].to(device), b["F_xs"].to(device)
                        pred, _ = model(extract_cond_8feat(u), f_xs)
                        errs_14.append((f_xs[:, :, 0] - pred).cpu().numpy())
                err14 = np.vstack(errs_14).astype(np.float32)
                res5 = err14[:, list(RESP_XS_IDX)]
                df_u = evaluate_residuals_by_unit(
                    fam, mname, seed, res5, bundle.info[ev], bundle.dyn[ev], bundle.secs[ev], bundle.half_early[ev]
                )
                df_u.to_csv(out_dir / f"{fam}.{mname}_s{seed}.unit.csv", index=False)
                np.save(out_dir / f"{fam}.{mname}_s{seed}.res.npy", res5)
                all_dfs.append(df_u)
                if bundle.T_eval_only is not None:
                    va_m = bundle.info[ev, 0] == 1
                    med = np.median(err14[va_m], axis=0)
                    mad = np.maximum(np.median(np.abs(err14[va_m] - med), axis=0), 1e-6)
                    z14 = np.abs((err14 - med) / mad)
                    cnames, cscores = model.component_scores(z14)
                    loc = evaluate_component_localization(cnames, cscores, bundle.T_eval_only[ev], bundle.info[ev])
                    loc.update({"family": fam, "method": mname, "seed": seed})
                    json.dump(loc, open(out_dir / f"{fam}.{mname}_s{seed}.loc.json", "w"), default=float)
                    loc_rows.append(loc)
                print(f"[E3] {fam} {mname} s{seed} best_val={best_val:.5f}", flush=True)

    if all_dfs and not tag:
        df_all = pd.concat(all_dfs, ignore_index=True)
        df_all.to_csv(out_dir / "e3_units.csv", index=False)
        agg = aggregate_seed_then_unit(df_all)
        agg.to_csv(out_dir / "e3_summary.csv", index=False)
        print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "fp100"]].round(4).to_string(index=False))
    if loc_rows and not tag:
        df_loc = pd.DataFrame(loc_rows)
        df_loc.to_csv(out_dir / "e3_localization.csv", index=False)
        print("\n=== 部件级定位准确率（对照真值 T10，仅评估用） ===")
        print(df_loc.groupby(["family", "method"])[["top1", "top3"]].mean().round(4))
    print(f"[E3{('-' + tag) if tag else ''}] new_runs={len(all_dfs)}", flush=True)


if __name__ == "__main__":
    main()
