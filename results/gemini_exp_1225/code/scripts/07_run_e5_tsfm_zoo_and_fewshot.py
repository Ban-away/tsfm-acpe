"""07_run_e5_tsfm_zoo_and_fewshot.py — E5 8 款 TSFM 跨基座选型 + 少样本/冷启动数据效率曲线（核心护城河！）。

高并发单跑调度：--only-backbone（骨干名 或 lagMLP/pureSSM 对照）/ --only-budget / --only-seed /
--partial-tag + skip-if-exists（已完成跑凭 {fam}.{method}_s{seed}.unit.csv 存在自动跳过）。
训练协议/种子/num_workers=0 确定性 loader 不变；多进程并发由 stage2_parallel.py 编排。
少样本子集索引 into 全量 PCA 缓存（缓存与预算无关，一次编码全量复用）。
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
from src.data.dataset import GasPathDataset, load_prepared, subsample_train_indices
from src.eval.metrics import aggregate_seed_then_unit
from src.losses.physics_losses import PhysicsCompositeLoss
from src.models.baselines import LagMLPBaseline
from src.models.hybrid_slow_fast import SlowFastPhysicsTSFM
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache, probe_backbone_status

# captain 2026-12-25 磁盘裁定（选项A）：flowstate P=128 全维 pca32 缓存 4 集需 26.3GB，
# 降 pca_dim=8 → 6.57GB（少样本线性探针 8 维起步，如实记录，不假装全维；
# 若 flowstate pca8 少样本显著优再议升维）。其余骨干保持 32。
# E5b（captain 批准）：random_flowstate/random_tirex2 同架构随机对照，
# pca_dim 与预训练版严格一致（8/32），确保唯一变量 = 预训练 vs 随机。
PCA_DIM_BY_BACKBONE = {"flowstate": 8, "random_flowstate": 8, "random_tirex2": 32}
DEFAULT_PCA_DIM = 32


def resolve_pca_cache(adapter, u_all, tr, cache_base: Path, bk: str, device: str):
    """按骨干取 pca_dim 拟合并缓存；sidecar 如实记录维度，复用校验防维度错配。"""
    import json
    pca_dim = PCA_DIM_BY_BACKBONE.get(bk, DEFAULT_PCA_DIM)
    tok_file = cache_base.with_suffix(".tokens.npy")
    glb_file = cache_base.with_suffix(".global.npy")
    sidecar = cache_base.with_suffix(".pca_dim.json")
    if tok_file.exists() and glb_file.exists() and sidecar.exists():
        rec = json.load(open(sidecar, encoding="utf-8"))
        if int(rec.get("pca_dim", -1)) != pca_dim:
            raise RuntimeError(
                f"{cache_base} 缓存 pca_dim={rec.get('pca_dim')} 与请求 {pca_dim} 不符；"
                f"请删除该缓存重建或统一配置（严禁静默复用错维缓存）"
            )
    tok_all, glb_all = fit_pca_and_cache(adapter, u_all, tr, cache_base, pca_dim=pca_dim, device=device)
    k = int(tok_all.shape[-1])
    if k != pca_dim:
        raise RuntimeError(f"{cache_base} 实际缓存维度 {k} != 请求 {pca_dim}（旧缓存复用错配）")
    if not sidecar.exists():
        json.dump(
            {"backbone": bk, "pca_dim": k, "P": int(tok_all.shape[2]),
             "note": "captain磁盘裁定A: flowstate=8, 其余=32 (2026-12-25)"},
            open(sidecar, "w", encoding="utf-8"), indent=2, ensure_ascii=False,
        )
    print(f"[cache] {cache_base.parent.name}/{bk} pca_dim={k} P={int(tok_all.shape[2])}", flush=True)
    return tok_all, glb_all, k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--backbones", nargs="+", default=["chronos2", "random_chronos2", "flowstate", "tirex2", "moirai2", "sundial", "timesfm25", "granite_ttm", "moment"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.25, 1.0])
    ap.add_argument("--flight-shots", nargs="+", type=int, default=[1, 2, 5])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only-backbone", default=None, help="骨干名 或 lagMLP/pureSSM 对照")
    ap.add_argument("--only-budget", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--partial-tag", default=None)
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e5_tsfm_zoo"
    out_dir.mkdir(parents=True, exist_ok=True)
    status = probe_backbone_status(args.models_root)
    ready_bks = [b for b in args.backbones if status.get(b, {}).get("status") == "READY"]
    skipped = [b for b in args.backbones if b not in ready_bks]
    if skipped:
        print(f"[WARN] 骨干未就绪跳过: {skipped}", flush=True)

    seeds = [args.only_seed] if args.only_seed is not None else args.seeds
    tag = args.partial_tag
    ob = args.only_backbone
    do_controls = ob in (None, "lagMLP", "pureSSM")
    do_tsfm = ob not in ("lagMLP", "pureSSM")
    tsfm_bks = [ob] if (ob and ob not in ("lagMLP", "pureSSM")) else ready_bks
    all_dfs = []

    for fam in resolve_families(args.datasets):
        bundle = load_prepared(args.out_root / "prepared" / fam)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        va_sel = va[select_val_subset(len(va), 1200, 42)]

        budgets = [(f"frac{int(round(f*100)):03d}", f, None) for f in args.fractions]
        budgets += [(f"flt{k}", None, k) for k in args.flight_shots]
        if args.only_budget:
            budgets = [b for b in budgets if b[0] == args.only_budget]

        def exists(method, seed):
            return (out_dir / f"{fam}.{method}_s{seed}.unit.csv").exists()

        # 非大模型强对照：纯 Lag-MLP + 纯 LPV-SSM
        if do_controls:
            for btag, frac, flts in budgets:
                for seed in seeds:
                    tr_sub = subsample_train_indices(bundle.info, tr, fraction=frac, flights_per_unit=flts, seed=seed)
                    tr_ds = GasPathDataset(bundle, tr_sub)
                    va_ds = GasPathDataset(bundle, va_sel)
                    ev_ds = GasPathDataset(bundle, ev)
                    if ob in (None, "lagMLP") and not exists(f"lagMLP__{btag}", seed):
                        m_mlp = LagMLPBaseline(in_dim=bundle.C_dyn.shape[1])
                        p_ev, _, st, meta = train_generic_head(
                            m_mlp, tr_ds, va_ds, ev_ds,
                            forward_fn=lambda net, b: net(b["C_dyn"]),
                            loss_fn=lambda b, p: torch.nn.functional.l1_loss(p, b["target"]),
                            device=device, epochs=args.epochs, seed=seed,
                        )
                        all_dfs.append(save_run_outputs(out_dir, fam, f"lagMLP__{btag}", seed, bundle, p_ev, state_dict=st, extra_meta=meta))
                        print(f"done {fam}.lagMLP__{btag}_s{seed}", flush=True)
                    if ob in (None, "pureSSM") and not exists(f"pureSSM__{btag}", seed):
                        m_ssm = SlowFastPhysicsTSFM(fusion_mode="none", use_phys_attn=False, use_hetero=False, cdyn_dim=bundle.C_dyn.shape[1])
                        p_ev, _, st, meta = train_generic_head(
                            m_ssm, tr_ds, va_ds, ev_ds,
                            forward_fn=lambda n, b: n(b["U"], b["D"], b["C_dyn"]),
                            loss_fn=lambda b, out: torch.nn.functional.l1_loss(out[0], b["target"]),
                            device=device, epochs=args.epochs, seed=seed,
                        )
                        all_dfs.append(save_run_outputs(out_dir, fam, f"pureSSM__{btag}", seed, bundle, p_ev, state_dict=st, extra_meta=meta))
                        print(f"done {fam}.pureSSM__{btag}_s{seed}", flush=True)

        # TSFM 骨干
        if do_tsfm:
            for bk in tsfm_bks:
                if status.get(bk, {}).get('status') != 'READY':
                    continue
                pending = [(btag, s) for btag, _, _ in budgets for s in seeds if not exists(f"{bk}__{btag}", s)]
                if not pending:
                    print(f"=== {fam}/{bk}: all exist, skip ===", flush=True)
                    continue
                adapter = UnifiedTSFMAdapter(bk, args.models_root, device=device)
                tok_all, glb_all, pca_k = resolve_pca_cache(
                    adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / bk, bk, device
                )
                del adapter
                loss_mod = PhysicsCompositeLoss(use_hetero=False)
                for btag, frac, flts in budgets:
                    for seed in seeds:
                        method = f"{bk}__{btag}"
                        if exists(method, seed):
                            continue
                        tr_sub = subsample_train_indices(bundle.info, tr, fraction=frac, flights_per_unit=flts, seed=seed)
                        tr_ds = GasPathDataset(bundle, tr_sub, tok_all[tr_sub], glb_all[tr_sub])
                        va_ds = GasPathDataset(bundle, va_sel, tok_all[va_sel], glb_all[va_sel])
                        ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev])
                        model = SlowFastPhysicsTSFM(
                            tsfm_global_dim=pca_k, tsfm_token_dim=pca_k, n_states=32,
                            cdyn_dim=bundle.C_dyn.shape[1], fusion_mode="hypernet",
                            use_phys_attn=False, use_hetero=False,
                        )
                        p_ev, _, st, meta = train_generic_head(
                            model, tr_ds, va_ds, ev_ds,
                            forward_fn=lambda n, b: n(b["U"], b["D"], b["C_dyn"], b["h_tokens"], b["h_global"]),
                            loss_fn=lambda b, out: loss_mod(b["target"], out[0]),
                            device=device, epochs=args.epochs, seed=seed,
                        )
                        meta = dict(meta) if meta else {}
                        meta["pca_dim"] = pca_k  # 如实记录每跑所用 PCA 维度
                        all_dfs.append(save_run_outputs(out_dir, fam, method, seed, bundle, p_ev, state_dict=st, extra_meta=meta))
                        print(f"done {fam}.{method}_s{seed}", flush=True)

    if all_dfs:
        df_all = pd.concat(all_dfs, ignore_index=True)
        suffix = f"_{tag}" if tag else ""
        df_all.to_csv(out_dir / f"e5_units{suffix}.csv", index=False)
        if not tag:
            agg = aggregate_seed_then_unit(df_all)
            agg.to_csv(out_dir / "e5_summary.csv", index=False)
            print(agg[["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1"]].round(4).to_string(index=False))
    print(f"[E5{('-' + tag) if tag else ''}] new_runs={len(all_dfs)}", flush=True)


if __name__ == "__main__":
    main()
