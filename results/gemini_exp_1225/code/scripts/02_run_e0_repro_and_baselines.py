"""02_run_e0_repro_and_baselines.py — E0 公平基线、亚 patch D 消融、同输入 c2 非大模型对照与 X_v 泄漏警示。

完整对照臂（对齐 01_总体方案与实验设计.md E0 十臂）：
  static_poly3 / lagInteract_ridge / lagMLP_cdyn / dilatedTCN_1Hz / cnn_ae(+cnn_ae_orig 字面) /
  e8orig(字面) + e8_ymap(Y空间映射) 双口径 / full_zero_withD / full_zero_noD / joint_both /
  c2(掩码 TSFM 跨传感器, e0_c2_masked.py 新跑) / c2_same_input_ridge / c2_same_input_mlp /
  X_v 泄漏警示（仅演示，严禁用于检测！）。

存档复用（e8orig/e8_ymap/joint_both）必须先通过 e0_audit_and_leakprep.py 的逐位对齐与
SHA256 核验（e0_archive_audit.json status=PASS），否则该臂记入 failed_tasks.csv 并跳过。
CNN-AE 重构对象为 e8_1224/{fam}.Yseq.npy（审计已验证端点==Y_raw 逐位一致），输入标准化
采用 e8stats 健康训练全局 mx/sx（与 E8-Orig 同口径，公平）。

诚信注意：服务器存档 multichannel_1224 的 c2 残差经审计确认未应用逐目标掩码（mc_train.py
仅 arm=='c' 掩码），含目标响应自身输入，属平凡复制，不纳入 E0 主对比；E0 的 c2 臂一律
使用 e0_c2_masked.py 的修复掩码版本（同 joint-both 架构 + 预注册 8ep 协议）。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import get_device, resolve_families, save_run_outputs, select_val_subset, train_generic_head
from src.data.dataset import GasPathDataset, load_prepared
from src.data.schema import PROXY_GROUPS_STATIC, RESP_NAMES, XS_NAMES
from src.eval.metrics import aggregate_seed_then_unit, roc_auc_fast
from src.models.baselines import (
    CNNAEBaseline,
    DilatedTCNBaseline,
    FullZeroAdapterBaseline,
    LagMLPBaseline,
    fit_cross_sensor_ridge,
)
from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache

E0_METHODS = [
    "static_poly3", "lagInteract_ridge", "c2_same_input_ridge", "c2_same_input_mlp",
    "lagMLP_cdyn", "dilatedTCN_1Hz", "full_zero_withD", "full_zero_noD",
    "cnn_ae", "cnn_ae_orig", "e8orig", "e8_ymap", "joint_both", "c2",
]


def _build_c2_feature_and_masks(bundle):
    """构建严格同 c2 的 W4 + X_s14 滞后差展平特征与逐目标屏蔽掩码（屏蔽自身 + 代理组）。"""
    # W4 8 点特征 (N, 4, 8) = C_dyn 的前 32 列
    w4 = bundle.C_dyn[:, :32].reshape(len(bundle.C_dyn), 4, 8)
    xs14 = np.asarray(bundle.F_xs, dtype=np.float32)  # (N, 14, 8)
    x_all = np.concatenate([w4, xs14], axis=1).reshape(len(w4), -1)  # (N, 18*8=144)

    names = ["alt", "Mach", "T2", "act"] + list(XS_NAMES)
    masks = np.ones((len(RESP_NAMES), 18 * 8), dtype=bool)
    for ri, rname in enumerate(RESP_NAMES):
        blocked = {rname}
        for grp in PROXY_GROUPS_STATIC:
            if rname in grp:
                blocked.update(grp)
        for bn in blocked:
            idx = names.index(bn)
            masks[ri, idx * 8 : (idx + 1) * 8] = False
    return x_all, masks


class CrossSensorMLP(nn.Module):
    """严格同 c2 输入（W4+X_s14 滞后差 144 维）的非大模型 MLP 对照：逐目标独立 MLP，
    每个目标仅允许其掩码放行列（屏蔽自身响应 + 静态代理组），与 Ridge 对照同掩码。"""

    def __init__(self, masks: np.ndarray, hidden: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.n_targets = masks.shape[0]
        for r in range(self.n_targets):
            self.register_buffer(f"cols_{r}", torch.from_numpy(np.flatnonzero(masks[r]).astype(np.int64)))
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(int(masks[r].sum()), hidden), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            ) for r in range(self.n_targets)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [self.mlps[r](x[:, getattr(self, f"cols_{r}")]) for r in range(self.n_targets)]
        return torch.cat(outs, dim=1)


class Xc2Dataset(Dataset):
    def __init__(self, x_all: np.ndarray, res_scaled: np.ndarray, idx: np.ndarray) -> None:
        self.x = np.asarray(x_all, dtype=np.float32)
        self.y = np.asarray(res_scaled, dtype=np.float32)
        self.idx = np.asarray(idx, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        g = int(self.idx[i])
        return {"x": torch.from_numpy(self.x[g].copy()), "target": torch.from_numpy(self.y[g].copy())}


class YseqDataset(Dataset):
    """CNN-AE 重构数据集：Yseq 健康训练全局标准化 (N,5,128)。target 仅用于批大小计数。"""

    def __init__(self, yseq_std: np.ndarray, res_scaled: np.ndarray, idx: np.ndarray) -> None:
        self.y = np.asarray(yseq_std, dtype=np.float32)
        self.t = np.asarray(res_scaled, dtype=np.float32)
        self.idx = np.asarray(idx, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        g = int(self.idx[i])
        return {"Yseq": torch.from_numpy(self.y[g].copy()), "target": torch.from_numpy(self.t[g].copy())}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_audit(out_dir: Path) -> dict:
    f = out_dir / "e0_archive_audit.json"
    if not f.exists():
        return {}
    return json.load(open(f, "r", encoding="utf-8"))


def _archive_arm_ok(audit: dict, fam: str, arm: str) -> bool:
    fa = audit.get("fams", {}).get(fam, {})
    return fa.get("status") == "PASS" and fa.get("arms", {}).get(arm, {}).get("ok", False)


def _load_verified_residual(path: Path, n_ev: int, n_resp: int = 5) -> np.ndarray:
    r = np.load(path)
    if r.ndim == 1:
        r = np.tile(r[:, None], (1, n_resp))
    assert r.shape == (n_ev, n_resp), f"{path} 形状 {r.shape} != ({n_ev},{n_resp})"
    assert np.isfinite(r).all(), f"{path} 含非有限值"
    return r.astype(np.float32)


def _env_snapshot() -> dict:
    import numpy, pandas, scipy, sklearn
    info = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
        "numpy": numpy.__version__, "pandas": pandas.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_num_threads": torch.get_num_threads(),
    }
    try:
        import transformers, chronos
        info["transformers"] = transformers.__version__
        info["chronos"] = getattr(chronos, "__version__", "unknown")
    except Exception as e:
        info["tsfm_import_note"] = str(e)
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    try:
        import subprocess
        info["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        info["git_sha"] = None
    return info


def _c2_arm(fam, bundle, n_ev, out_dir, seeds, all_dfs, record_failure):
    """c2 本体（修复掩码版，e0_c2_masked.py 产出；严禁使用未掩码存档）。"""
    c2_dir = out_dir / "c2_masked"
    for seed in seeds:
        try:
            p = c2_dir / f"{fam}.c2m_{seed}.npy"
            if not p.exists():
                raise RuntimeError(f"掩码 c2 残差缺失: {p}（先运行 e0_c2_masked.py）")
            r = _load_verified_residual(p, n_ev)
            sha_f = c2_dir / f"{fam}.c2m_{seed}.sha256.json"
            if sha_f.exists():
                expect = json.load(open(sha_f))[p.name]
                actual = _sha256_file(p)
                if expect != actual:
                    raise RuntimeError(f"c2 残差 SHA256 不匹配: {p}")
            meta = {"source": str(p), "sha256": _sha256_file(p),
                    "provenance": "e0_c2_masked.py (masking fixed per preregistration; archived unmasked c2 excluded)"}
            all_dfs.append(save_run_outputs(out_dir, fam, "c2", seed, bundle, None, extra_meta=meta, direct_res_ev=r))
        except Exception as e:
            record_failure(fam, "c2", seed, e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["MVP4"])
    ap.add_argument("--out-root", type=Path, default=Path("/root/autodl-tmp/gemini_exp_1225"))
    ap.add_argument("--models-root", type=Path, default=Path("/root/autodl-tmp/models"))
    ap.add_argument("--archive-root", type=Path, default=Path("/root/autodl-tmp"),
                    help="e8_1224 / joint_1224 冻结协议存档根目录")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 789])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--include-leak-demo", action="store_true")
    ap.add_argument("--skip-tsfm", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--partial-tag", default=None, help="多卡分片标记：输出 e0_units_{tag}.csv 等，供合并")
    ap.add_argument("--skip-c2", action="store_true", help="跳过 c2 本体臂（其残差依赖未就绪时分片先行）")
    ap.add_argument("--only-c2", action="store_true", help="仅运行 c2 本体臂（补齐分片用）")
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = args.out_root / "e0_baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    fams = resolve_families(args.datasets)
    tag = args.partial_tag or "full"
    audit = _load_audit(out_dir)

    cfg = {
        "script": "02_run_e0_repro_and_baselines.py", "tag": tag,
        "datasets": fams, "seeds": args.seeds, "epochs": args.epochs,
        "include_leak_demo": args.include_leak_demo, "skip_tsfm": args.skip_tsfm,
        "skip_c2": args.skip_c2, "only_c2": args.only_c2,
        "device": device, "methods": E0_METHODS,
        "out_root": str(args.out_root), "models_root": str(args.models_root),
        "archive_root": str(args.archive_root),
        "c2_protocol": "e0_c2_masked.py: joint-both raw768 head + masked W4+X_s14(144), 8ep BS384 lr.003 wd.001 L1 clip1 1200val rng42",
        "cnn_ae_protocol": "CNNAEBaseline(5,128,64) on e8stats-standardized Yseq, unified 12ep BS384 lr3e-3 wd1e-3; ymap endpoint + orig literal dual",
        "e8orig_note": "literal score = per-element squared recon error time-mean -> channel max (std space), tiled to 5 so robust/max degenerates to scalar",
        "archive_reuse": "e8orig/e8_ymap/joint_both from frozen-protocol archives after bitwise alignment + SHA256 audit",
        "c2_archive_excluded": "multichannel_1224 archived c2 residuals UNMASKED (mc_train.py bug) -> excluded from E0 main comparison",
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    json.dump(cfg, open(out_dir / f"run_config_{tag}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(_env_snapshot(), open(out_dir / f"env_snapshot_{tag}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    all_dfs: List[pd.DataFrame] = []
    leak_rows: List[dict] = []
    failed_rows: List[dict] = []

    def record_failure(fam: str, method: str, seed: int, exc: Exception) -> None:
        failed_rows.append({
            "family": fam, "method": method, "seed": seed,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=6),
        })
        print(f"[FAILED] {fam}/{method}/s{seed}: {exc}", flush=True)

    for fam in fams:
        bundle = load_prepared(args.out_root / "prepared" / fam, load_sensors=True)
        tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
        ev = np.r_[va, te]
        n_ev = len(ev)
        va_sel = va[select_val_subset(len(va), 1200, 42)]
        fa = audit.get("fams", {}).get(fam, {})
        print(f"=== {fam}: n_train={len(tr)} n_val={len(va)} n_test={len(te)} audit={fa.get('status', 'MISSING')} ===", flush=True)

        if args.only_c2:
            _c2_arm(fam, bundle, n_ev, out_dir, args.seeds, all_dfs, record_failure)
            continue

        # 1. 静态三次多项式基准 (pred_scaled == 0)
        try:
            all_dfs.append(save_run_outputs(out_dir, fam, "static_poly3", 0, bundle, np.zeros((n_ev, 5), dtype=np.float32)))
        except Exception as e:
            record_failure(fam, "static_poly3", 0, e)

        # 2. 闭式滞后与工况交互岭回归 (lagInteract)
        try:
            u_end = bundle.C_dyn[:, :4].astype(np.float64)
            lags = bundle.C_dyn[:, 4:32].astype(np.float64)
            z_int = np.column_stack([lags, *[lags * u_end[:, i : i + 1] for i in range(4)]])
            m = z_int[tr]
            beta = np.linalg.solve(m.T @ m + 1e-3 * np.eye(m.shape[1]), m.T @ bundle.res_scaled[tr].astype(np.float64))
            pred_int = (z_int[ev] @ beta).astype(np.float32)
            all_dfs.append(save_run_outputs(out_dir, fam, "lagInteract_ridge", 0, bundle, pred_int))
        except Exception as e:
            record_failure(fam, "lagInteract_ridge", 0, e)

        # 3. 严格同 c2 输入的非大模型对照（Ridge 闭式 + MLP 神经）
        xc2, masks = _build_c2_feature_and_masks(bundle)
        try:
            if bundle.F_xs is None:
                raise RuntimeError("F_xs 缺失，无法构建 c2 同输入特征")
            pred_c2r = fit_cross_sensor_ridge(xc2[tr], bundle.res_scaled[tr], xc2[ev], masks, alpha=1e-2)
            all_dfs.append(save_run_outputs(out_dir, fam, "c2_same_input_ridge", 0, bundle, pred_c2r))
        except Exception as e:
            record_failure(fam, "c2_same_input_ridge", 0, e)

        for seed in args.seeds:
            try:
                m_mlp_c2 = CrossSensorMLP(masks, hidden=128)
                tr_x = Xc2Dataset(xc2, bundle.res_scaled, tr)
                va_x = Xc2Dataset(xc2, bundle.res_scaled, va_sel)
                ev_x = Xc2Dataset(xc2, bundle.res_scaled, ev)
                p_ev, _, st, meta = train_generic_head(
                    m_mlp_c2, tr_x, va_x, ev_x,
                    forward_fn=lambda net, b: net(b["x"]),
                    loss_fn=lambda b, p: F.l1_loss(p, b["target"]),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, "c2_same_input_mlp", seed, bundle, p_ev, state_dict=st, extra_meta=meta))
            except Exception as e:
                record_failure(fam, "c2_same_input_mlp", seed, e)

        # 4. 神经非大模型基线（Lag-MLP & 1Hz 扩张 TCN）
        tr_ds = GasPathDataset(bundle, tr)
        va_ds = GasPathDataset(bundle, va_sel)
        ev_ds = GasPathDataset(bundle, ev)
        for seed in args.seeds:
            try:
                m_mlp = LagMLPBaseline(in_dim=bundle.C_dyn.shape[1], hidden=128)
                p_ev, _, st, meta = train_generic_head(
                    m_mlp, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda net, b: net(b["C_dyn"]),
                    loss_fn=lambda b, p: F.l1_loss(p, b["target"]),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, "lagMLP_cdyn", seed, bundle, p_ev, state_dict=st, extra_meta=meta))
            except Exception as e:
                record_failure(fam, "lagMLP_cdyn", seed, e)
            try:
                m_tcn = DilatedTCNBaseline(n_cond=4, channels=32, cdyn_dim=bundle.C_dyn.shape[1])
                p_ev, _, st, meta = train_generic_head(
                    m_tcn, tr_ds, va_ds, ev_ds,
                    forward_fn=lambda net, b: net(b["U"], b["C_dyn"]),
                    loss_fn=lambda b, p: F.l1_loss(p, b["target"]),
                    device=device, epochs=args.epochs, seed=seed,
                )
                all_dfs.append(save_run_outputs(out_dir, fam, "dilatedTCN_1Hz", seed, bundle, p_ev, state_dict=st, extra_meta=meta))
            except Exception as e:
                record_failure(fam, "dilatedTCN_1Hz", seed, e)

        # 5. stage5 full-zero（有 D vs 去 D 亚 patch 败因实证对照！）
        if (not args.skip_tsfm) and (args.models_root / "amazon" / "chronos-2").exists():
            try:
                adapter = UnifiedTSFMAdapter("chronos2", args.models_root, device=device)
                tok_all, glb_all = fit_pca_and_cache(
                    adapter, np.asarray(bundle.U), tr, args.out_root / "cache" / fam / "chronos2", pca_dim=32, device=device
                )
                del adapter
                tr_tds = GasPathDataset(bundle, tr, tsfm_tokens=tok_all[tr], tsfm_global=glb_all[tr])
                va_tds = GasPathDataset(bundle, va_sel, tsfm_tokens=tok_all[va_sel], tsfm_global=glb_all[va_sel])
                ev_tds = GasPathDataset(bundle, ev, tsfm_tokens=tok_all[ev], tsfm_global=glb_all[ev])
                for use_d in (True, False):
                    mname = "full_zero_withD" if use_d else "full_zero_noD"
                    for seed in args.seeds:
                        try:
                            net = FullZeroAdapterBaseline(tsfm_dim=32, use_subpatch_d=use_d)
                            p_ev, _, st, meta = train_generic_head(
                                net, tr_tds, va_tds, ev_tds,
                                forward_fn=lambda n, b: n(b["h_tokens"], b["C_dyn"][:, :32], b["D"].reshape(b["D"].size(0), 8, 64)),
                                loss_fn=lambda b, p: F.l1_loss(p, b["target"]),
                                device=device, epochs=args.epochs, seed=seed,
                            )
                            all_dfs.append(save_run_outputs(out_dir, fam, mname, seed, bundle, p_ev, state_dict=st, extra_meta=meta))
                        except Exception as e:
                            record_failure(fam, mname, seed, e)
            except Exception as e:
                for use_d in (True, False):
                    mname = "full_zero_withD" if use_d else "full_zero_noD"
                    for seed in args.seeds:
                        record_failure(fam, mname, seed, e)
        elif not args.skip_tsfm:
            for mname in ("full_zero_withD", "full_zero_noD"):
                for seed in args.seeds:
                    record_failure(fam, mname, seed, RuntimeError("chronos-2 权重缺失"))

        # 6. CNN-AE 强重构基线（Yseq 端点映射 + 字面重构分数双报）
        try:
            if not _archive_arm_ok(audit, fam, "cnn_ae_yseq"):
                raise RuntimeError("Yseq 审计未通过，CNN-AE 禁用")
            yseq = np.load(args.archive_root / "e8_1224" / f"{fam}.Yseq.npy")
            st8 = np.load(args.archive_root / "e8_1224" / f"{fam}.e8stats.npz")
            mx, sx = st8["mx"].astype(np.float64), st8["sx"].astype(np.float64)
            sy = bundle.sy.astype(np.float64)
            yseq_std = ((yseq.astype(np.float64) - mx[None, :, None]) / sx[None, :, None]).astype(np.float32)
            assert np.isfinite(yseq_std).all()
            tr_y = YseqDataset(yseq_std, bundle.res_scaled, tr)
            va_y = YseqDataset(yseq_std, bundle.res_scaled, va_sel)
            ev_y = YseqDataset(yseq_std, bundle.res_scaled, ev)
            for seed in args.seeds:
                try:
                    ae = CNNAEBaseline(n_channels=5, seq_len=128, latent_dim=64)
                    recon_ev, _, st, meta = train_generic_head(
                        ae, tr_y, va_y, ev_y,
                        forward_fn=lambda net, b: net(b["Yseq"]),
                        loss_fn=lambda b, p: F.l1_loss(p, b["Yseq"]),
                        device=device, epochs=args.epochs, seed=seed,
                    )
                    meta = dict(meta)
                    meta["input_norm"] = "e8stats global healthy-train mx/sx (float64 ddof0+1e-6)"
                    meta["stats_sha256"] = str(st8["stats_sha256"]) if "stats_sha256" in st8 else None
                    # Y 空间映射：端点重构残差 -> sy 归一（与 e8_ymap 同空间）
                    e_end = ((yseq_std[ev, :, -1].astype(np.float64) - recon_ev[:, :, -1].astype(np.float64))
                             * (sx / sy)[None, :]).astype(np.float32)
                    all_dfs.append(save_run_outputs(out_dir, fam, "cnn_ae", seed, bundle, None,
                                                    state_dict=st, extra_meta=meta, direct_res_ev=e_end))
                    # 字面口径：逐元素平方误差时间均值 -> 通道 max（标准化空间），平铺 5 通道
                    lit = ((yseq_std[ev].astype(np.float64) - recon_ev.astype(np.float64)) ** 2).mean(axis=2).max(axis=1)
                    all_dfs.append(save_run_outputs(out_dir, fam, "cnn_ae_orig", seed, bundle, None,
                                                    extra_meta=meta, direct_res_ev=np.tile(lit[:, None], (1, 5)).astype(np.float32)))
                except Exception as e:
                    record_failure(fam, "cnn_ae", seed, e)
        except Exception as e:
            for seed in args.seeds:
                record_failure(fam, "cnn_ae", seed, e)

        # 7. 冻结协议存档复用臂：joint_both / e8_ymap / e8orig（审计 PASS 才允许）
        archive_specs = {
            "joint_both": args.archive_root / "joint_1224" / f"{fam}.both_{{seed}}.npy",
            "e8_ymap": args.archive_root / "e8_1224" / f"{fam}.e8_{{seed}}.npy",
            "e8orig": args.archive_root / "e8_1224" / f"{fam}.e8_{{seed}}.orig.npy",
        }
        for mname, pat in archive_specs.items():
            for seed in args.seeds:
                try:
                    if not _archive_arm_ok(audit, fam, mname):
                        raise RuntimeError(f"{mname} 存档审计未通过")
                    p = Path(str(pat).format(seed=seed))
                    r = _load_verified_residual(p, n_ev)
                    meta = {"source": str(p), "sha256": _sha256_file(p),
                            "provenance": "frozen-protocol archive, bitwise-aligned + sha256 verified (e0_archive_audit.json)"}
                    if mname == "e8orig":
                        meta["literal_score"] = "per-element squared recon error time-mean -> channel max (std space); tiled to 5"
                    all_dfs.append(save_run_outputs(out_dir, fam, mname, seed, bundle, None, extra_meta=meta, direct_res_ev=r))
                except Exception as e:
                    record_failure(fam, mname, seed, e)

        # 8. c2 本体（修复掩码版，e0_c2_masked.py 产出；严禁使用未掩码存档）
        if not args.skip_c2:
            _c2_arm(fam, bundle, n_ev, out_dir, args.seeds, all_dfs, record_failure)

        # 9. X_v 泄漏警示演示（仅计算单变量最大 z 分数早期 AUC，严禁用于检测！）
        xv_file = args.out_root / "prepared" / fam / "LEAK_DEMO_ONLY_xv_end.npy"
        if args.include_leak_demo:
            try:
                if not xv_file.exists():
                    raise RuntimeError("LEAK_DEMO_ONLY_xv_end.npy 缺失（先运行 e0_audit_and_leakprep.py）")
                xv = np.load(xv_file)
                assert xv.shape[0] == len(bundle.info)
                valid_cols = np.all(np.isfinite(xv), axis=0) & (np.std(xv[va], axis=0) > 1e-12)
                xvv = xv[:, valid_cols]
                med = np.median(xvv[va], axis=0)
                mad = np.maximum(np.median(np.abs(xvv[va] - med), axis=0), 1e-7)
                s_leak = np.abs((xvv - med) / mad).max(axis=1)
                h_te = te[bundle.info[te, 3] == 1]
                e_te = te[(bundle.info[te, 3] == 0) & (bundle.info[te, 4] < 0.1)]
                leak_rows.append({
                    "family": fam,
                    "xv_leak_early_auc_FORBIDDEN": roc_auc_fast(s_leak[h_te], s_leak[e_te]),
                    "n_valid_xv_cols": int(valid_cols.sum()),
                    "note": "DEMO ONLY - X_v is forbidden as detector input (surge-margin leakage)",
                })
            except Exception as e:
                record_failure(fam, "xv_leak_demo", 0, e)

    df_all = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
    df_all.to_csv(out_dir / f"e0_units_{tag}.csv", index=False)
    if len(df_all):
        agg = aggregate_seed_then_unit(df_all)
        agg.to_csv(out_dir / f"e0_summary_{tag}.csv", index=False)
        cols = [c for c in ["family", "method", "err", "dynerr", "lateauc_p1", "earlyauc_p1", "dyn_fp_share", "fp100", "by10"] if c in agg.columns]
        print(agg[cols].round(4).to_string(index=False), flush=True)
    if leak_rows:
        pd.DataFrame(leak_rows).to_csv(out_dir / f"e0_xv_leak_{tag}.csv", index=False)
    pd.DataFrame(failed_rows, columns=["family", "method", "seed", "error", "traceback"]).to_csv(
        out_dir / f"failed_tasks_{tag}.csv", index=False)
    print(f"[E0-{tag}] arms_done={len(all_dfs)} failed={len(failed_rows)} leak_rows={len(leak_rows)}", flush=True)
    if failed_rows:
        sys.exit(2)


if __name__ == "__main__":
    main()
