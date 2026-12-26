"""a4_verify_vm.py — V/M 接续臂 + 完整性校验/缓存恢复 + 72 位置终态清单。

独立脚本，绝不修改在跑的 a4_verify.py（仅以只读方式 import 复用其常量/工具）。
V/M 与首批 R/N/K/Q 同头同协议（E8 冠军 A4），同 chronos2 PCA-32 只读缓存，
同 1200 健康验证窗 seed42 选轮，模型构造前 set_seed(seed)，12ep BS384 lr3e-3。

新增两臂（接续，首批 orchestrate 完成后自动接同队列填卡）：
  V = A4_eqcap_nonneg : 等容量非负第二值分支。保留 A4 第二独立值投影 v_neg 与参数量、
                        增益 neg_gain 及其余全部计算不变；仅把第二权重
                        tanh(logits)×softmax(logits) → abs(tanh(logits))×softmax(logits)。
                        同容量同权重幅值，验「位置变符号」是否有效。参与参数=141025（同 A4）。
  M = A4_plain_xattn  : 普通交叉注意力。同骨干/D/56 维条件/5 普通可学习输出查询/同头数读出，
                        标准缩放点积 softmax，去物理通道偏置/时间衰减核/第二值分支；
                        以 128→68→128 逐位置残差 FFN 补偿容量（有实际梯度），
                        参与参数≈141005（目标 141025 ±5%，实测差 0.014%）。

完整性/恢复（captain ③）：
  --mode validate : 校验 4 随机缓存(meta/哈希/形状/有限性) + 每训练位置(.run.json+权重/残差/指标三件哈希)
                    + 48 复用(.reuse.json)，重建 reuse_manifest.json，生成 72+48 位置终态清单。
  --mode cache    :  validity-checked 随机缓存重建（验 meta/哈希/形状再 skip，损坏则删 claim 重建）。
单调度器：5GPU 信号量锁 + 原子 .claim(O_EXCL) + 心跳 + PID。OMP/MKL/OPENBLAS=1。
用法：
  python a4_verify_vm.py --mode orchestrate   # 等首批毕→V/M 24 跑五卡并发→重汇总
  python a4_verify_vm.py --mode validate      # 完整性校验 + 72 位置终态清单（可随时跑，CPU）
  python a4_verify_vm.py --mode run --fam DS02 --arm A4_eqcap_nonneg --seed 42
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

# 只读复用首批脚本的常量/工具（不修改它）
import a4_verify as base
from a4_verify import (OUT, GEMINI, MODELS, FAMS, SEEDS, FAM_SIZE, RANDOM_INIT_SEED,
                       PCA_DIM, EPOCHS, A4_BASE, ARMS, PROTOCOL, REUSE_SOURCES,
                       log, sha256_of, write_json, claim_file, load_tokens)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.attention_physics import PhysicsCrossAttentionHead
from src.utils.reproducibility import set_seed

# 接续臂：name -> (kind, backbone)
VM_ARMS = {
    "A4_eqcap_nonneg": dict(kind="V", backbone="chronos2"),
    "A4_plain_xattn": dict(kind="M", backbone="chronos2"),
}
ARM_LETTER = {"A4_random_same_arch": "R", "A4_no_tsfm": "N", "A4_de_K": "K",
              "A4_de_Q": "Q", "A4_eqcap_nonneg": "V", "A4_plain_xattn": "M"}
M_TARGET_PARTICIPATING = 141025
M_TOL = 0.05


# ---------------------------------------------------------------- V head
class VHead(PhysicsCrossAttentionHead):
    """等容量非负第二值分支：与 A4 完全同 __init__（同参数量），仅 forward 中
    第二权重 tanh(logits) → abs(tanh(logits))，其余计算/增益/投影逐字不变。"""

    def forward(self, D, C_dyn, h_tokens=None):
        b = C_dyn.size(0)
        tok = C_dyn.new_zeros(b, self.n_patches, self.n_cond, self.d_model)
        if self.use_tsfm and h_tokens is not None and self.tsfm_proj is not None:
            tok = tok + self.tsfm_proj(self._align_tsfm_tokens(h_tokens, b))
        if self.use_subpatch_d and self.sub_proj is not None:
            d_pc = D.reshape(b, self.n_patches, self.n_cond, -1)
            tok = tok + self.sub_proj(d_pc)
        tok = self.kv_norm(tok).reshape(b, self.n_patches * self.n_cond, self.d_model)
        k = self.k_proj(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
        v_pos = self.v_pos(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
        v_neg = (self.v_neg(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
                 if (self.use_signed_value and self.v_neg is not None) else None)
        q_dyn = self.q_mod(C_dyn)[:, None, :]
        if self.use_multi_query and self.q_resp is not None:
            q_base = self.q_resp[None, :, :] + q_dyn
        else:
            q_base = (self.q_shared[None, :, :] + q_dyn).expand(b, self.n_resp, self.d_model)
        q = q_base.reshape(b, self.n_resp, self.n_heads, self.d_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        c_bias = self.cond_bias[:, :, None, :].expand(self.n_heads, self.n_resp, self.n_patches, self.n_cond)
        logits = logits + c_bias.reshape(1, self.n_heads, self.n_resp, -1)
        eff_tau = None
        if self.use_asym_kernel:
            alpha = F.softplus(self.alpha_net(C_dyn)).view(b, self.n_resp, self.n_heads).transpose(1, 2)
            logits = logits - alpha[..., None] * self.dt_grid[None, None, None, :]
            eff_tau = 1.0 / alpha.clamp_min(1e-6)
        attn_pos = logits.softmax(dim=-1)
        out_feat = torch.matmul(attn_pos, v_pos)
        if v_neg is not None:
            # —— 唯一改动：tanh → abs(tanh)（非负第二权重，同容量同幅值）——
            signed_w = torch.abs(torch.tanh(logits)) * attn_pos
            out_feat = out_feat + self.neg_gain[None, ..., :] * torch.matmul(signed_w, v_neg)
        out_feat = out_feat.transpose(1, 2).reshape(b, self.n_resp, self.d_model)
        du_only = C_dyn[:, self.n_cond:]
        d_energy = torch.sqrt(D.pow(2).mean(dim=(1, 2)) + 1e-16)
        zero_mask = ((D.abs().amax(dim=(1, 2)) > 0) | (du_only.abs().amax(dim=1) > 0)).to(D.dtype)
        preds = []
        if self.use_zero_gate:
            gate = torch.tanh(F.softplus(self.gate_scale)[None, :] * d_energy[:, None])
            gate = gate * (1.0 + 0.5 * torch.tanh(self.gate_mod(C_dyn))) * zero_mask[:, None]
            for r in range(self.n_resp):
                preds.append(self.zero_readouts[r](out_feat[:, r, :]) * gate[:, r:r + 1])
            pred = torch.cat(preds, dim=1) + self.direct_dyn(du_only)
        else:
            for r in range(self.n_resp):
                preds.append(self.resp_heads[r](torch.cat([out_feat[:, r, :], C_dyn], dim=1)))
            pred = torch.cat(preds, dim=1) + self.direct_dyn(du_only)
        aux = {"attn_pos": attn_pos.detach()}
        if eff_tau is not None:
            aux["eff_tau_sec"] = eff_tau.detach()
        if self.use_zero_gate:
            aux["zero_gate"] = gate.detach()
        return pred, aux


# ---------------------------------------------------------------- M head
class MHead(nn.Module):
    """普通缩放点积交叉注意力（去物理偏置/时间核/第二值分支）+ 128→68→128 逐位置残差 FFN。
    同骨干/D/56 维条件/5 普通可学习查询/同头数读出；参与参数≈141005（目标 141025±5%）。"""

    def __init__(self, in_tsfm_dim=32, d_model=128, n_heads=4, n_resp=5, n_cond=4,
                 n_patches=8, subpatch_dim=64, cdyn_dim=56, ffn_hidden=68, dropout=0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.d_head = d_model, n_heads, d_model // n_heads
        self.n_resp, self.n_cond, self.n_patches = n_resp, n_cond, n_patches
        self.tsfm_proj = nn.Linear(in_tsfm_dim, d_model, bias=False)
        self.sub_proj = nn.Linear(subpatch_dim // n_cond, d_model, bias=False)
        self.kv_norm = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_resp = nn.Parameter(torch.randn(n_resp, d_model) * 0.05)
        self.q_mod = nn.Sequential(nn.Linear(cdyn_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        # 逐位置残差 FFN（实际梯度补偿容量）
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_hidden), nn.SiLU(), nn.Linear(ffn_hidden, d_model))
        self.resp_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model + cdyn_dim, d_model // 2), nn.SiLU(),
                          nn.Dropout(dropout), nn.Linear(d_model // 2, 1))
            for _ in range(n_resp)])
        self.direct_dyn = nn.Linear(cdyn_dim - n_cond, n_resp, bias=False)
        nn.init.zeros_(self.direct_dyn.weight)

    def _align(self, h, b):
        if h.dim() == 4:
            if h.size(1) == self.n_cond:
                hh = h[:, :, :self.n_patches, :].transpose(1, 2)
            else:
                hh = h[:, :self.n_patches, :self.n_cond, :]
            if hh.size(1) != self.n_patches:
                hh = F.interpolate(hh.permute(0, 2, 3, 1).reshape(b * self.n_cond, hh.size(-1), hh.size(1)),
                                   size=self.n_patches, mode="linear", align_corners=False
                                   ).reshape(b, self.n_cond, hh.size(-1), self.n_patches).permute(0, 3, 1, 2)
            return hh
        l_len, d_in = h.size(1), h.size(2)
        h_p = F.interpolate(h.transpose(1, 2), size=self.n_patches, mode="linear", align_corners=False).transpose(1, 2) if l_len != self.n_patches else h
        return h_p[:, :, None, :].expand(b, self.n_patches, self.n_cond, d_in)

    def forward(self, D, C_dyn, h_tokens=None):
        b = C_dyn.size(0)
        tok = C_dyn.new_zeros(b, self.n_patches, self.n_cond, self.d_model)
        if h_tokens is not None:
            tok = tok + self.tsfm_proj(self._align(h_tokens, b))
        tok = tok + self.sub_proj(D.reshape(b, self.n_patches, self.n_cond, -1))
        tok = self.kv_norm(tok).reshape(b, self.n_patches * self.n_cond, self.d_model)
        k = self.k_proj(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(tok).reshape(b, -1, self.n_heads, self.d_head).transpose(1, 2)
        q = (self.q_resp[None, :, :] + self.q_mod(C_dyn)[:, None, :]).reshape(b, self.n_resp, self.n_heads, self.d_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)  # 标准缩放点积，无物理偏置/时间核
        attn = logits.softmax(dim=-1)
        out_feat = torch.matmul(attn, v).transpose(1, 2).reshape(b, self.n_resp, self.d_model)
        out_feat = out_feat + self.ffn(out_feat)  # 逐位置残差 FFN
        du_only = C_dyn[:, self.n_cond:]
        preds = [self.resp_heads[r](torch.cat([out_feat[:, r, :], C_dyn], dim=1)) for r in range(self.n_resp)]
        pred = torch.cat(preds, dim=1) + self.direct_dyn(du_only)
        return pred, {"attn_pos": attn.detach()}


def build_vm_model(arm, cdyn_dim):
    if VM_ARMS[arm]["kind"] == "V":
        return VHead(in_tsfm_dim=PCA_DIM, d_model=128, n_heads=4, cdyn_dim=cdyn_dim, **A4_BASE)
    return MHead(in_tsfm_dim=PCA_DIM, d_model=128, n_heads=4, cdyn_dim=cdyn_dim)


def participating_params(model, kind):
    total = sum(p.numel() for p in model.parameters())
    if kind == "V":  # q_shared(128) 在 multi_query 开启时不参与计算图
        return total - model.q_shared.numel(), total
    return total, total


# ---------------------------------------------------------------- single run
def mode_run(args):
    from scripts._common import save_run_outputs, select_val_subset, train_generic_head
    from src.data.dataset import GasPathDataset, load_prepared
    fam, arm, seed = args.fam, args.arm, args.seed
    assert fam in FAMS and arm in VM_ARMS and seed in SEEDS
    kind, backbone = VM_ARMS[arm]["kind"], VM_ARMS[arm]["backbone"]
    runs = OUT / "runs"
    tag = f"{fam}.{arm}_s{seed}"
    if (runs / f"{tag}.unit.csv").exists():
        log(f"skip {tag} (exists)")
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_prepared(GEMINI / "prepared" / fam)
    tr, va, te = bundle.tr_idx, bundle.va_idx, bundle.te_idx
    ev = np.r_[va, te]
    va_sel = va[select_val_subset(len(va), 1200, 42)]
    tok_all, glb_all = load_tokens(fam, backbone)
    tr_ds = GasPathDataset(bundle, tr, tok_all[tr], glb_all[tr])
    va_ds = GasPathDataset(bundle, va_sel, tok_all[va_sel], glb_all[va_sel])
    ev_ds = GasPathDataset(bundle, ev, tok_all[ev], glb_all[ev])
    set_seed(seed)  # 模型构造前固定种子
    model = build_vm_model(arm, bundle.C_dyn.shape[1])
    part, total = participating_params(model, kind)
    if kind == "M":
        assert abs(part - M_TARGET_PARTICIPATING) <= M_TOL * M_TARGET_PARTICIPATING, \
            f"M 参与参数 {part} 超出 141025±5%"
    log(f"start {tag} kind={kind} backbone={backbone} participating={part} total={total} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}")
    p_ev, _, st, meta = train_generic_head(
        model, tr_ds, va_ds, ev_ds,
        forward_fn=lambda net, b: net(b["D"], b["C_dyn"], b.get("h_tokens")),
        loss_fn=lambda b, out: F.l1_loss(out[0], b["target"]),
        device=device, epochs=EPOCHS, seed=seed)
    meta = dict(meta)
    meta.update(arm=arm, kind=kind, backbone=backbone, fam=fam, seed=seed,
                participating_params=part, total_params=total, pca_dim=PCA_DIM,
                seed_before_model_init=True, protocol=PROTOCOL,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""), argv=sys.argv, cwd=os.getcwd())
    save_run_outputs(runs, fam, arm, seed, bundle, p_ev, state_dict=st, extra_meta=meta)
    hashes = {f"{tag}.{e}": sha256_of(runs / f"{tag}.{e}") for e in ("res.npy", "pt", "unit.csv")}
    write_json(runs / f"{tag}.run.json", dict(tag=tag, meta=meta, sha256=hashes,
                                             diverged=bool(meta.get("diverged", False))))
    log(f"done {tag} best_epoch={meta.get('best_epoch')} participating={part} diverged={meta.get('diverged')}")
    return 0


# ---------------------------------------------------------------- cache recovery
def cache_valid(fam):
    """验 meta/哈希/形状/有限性，全通过才算有效（防预分配不完整 .npy 误 skip）。"""
    cdir = OUT / "cache" / fam
    base_p = cdir / "random_chronos2"
    tok_f, glb_f = base_p.with_suffix(".tokens.npy"), base_p.with_suffix(".global.npy")
    meta_f, sha_f = cdir / "random_chronos2.meta.json", cdir / "random_chronos2.sha256.json"
    if not (tok_f.exists() and glb_f.exists() and meta_f.exists() and sha_f.exists()):
        return False, "missing_files"
    try:
        meta = json.load(open(meta_f, encoding="utf-8"))
        sh = json.load(open(sha_f, encoding="utf-8"))
        tok = np.load(tok_f, mmap_mode="r")
        glb = np.load(glb_f, mmap_mode="r")
        if list(tok.shape) != meta.get("tokens_shape"):
            return False, f"shape_mismatch {tok.shape} vs {meta.get('tokens_shape')}"
        if sh.get(tok_f.name) != sha256_of(tok_f) or sh.get(glb_f.name) != sha256_of(glb_f):
            return False, "sha256_mismatch"
        s = np.asarray(tok[:64], dtype=np.float32)
        if not np.isfinite(s).all():
            return False, "non_finite_sample"
        return True, "ok"
    except Exception as e:
        return False, f"error:{e!r}"


def mode_cache(args):
    from src.data.dataset import load_prepared
    from src.models.tsfm_backbones import UnifiedTSFMAdapter, fit_pca_and_cache
    fam = args.fam
    ok, why = cache_valid(fam)
    if ok:
        log(f"skip cache {fam} (valid: {why})")
        return 0
    log(f"cache {fam} invalid ({why}) → rebuild")
    cdir = OUT / "cache" / fam
    for f in ("random_chronos2.tokens.npy", "random_chronos2.global.npy",
              "random_chronos2.meta.json", "random_chronos2.sha256.json"):
        p = cdir / f
        if p.exists():
            p.unlink()
    claim = OUT / "markers" / f"cache_{fam}.claim"
    if claim.exists():
        claim.unlink()
    if not claim_file(claim):
        log(f"cache {fam} claimed by other, exit")
        return 3
    rc = 1
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bundle = load_prepared(GEMINI / "prepared" / fam)
        set_seed(RANDOM_INIT_SEED)
        adapter = UnifiedTSFMAdapter("random_chronos2", MODELS, device=device)
        t0 = time.time()
        tok, glb = fit_pca_and_cache(adapter, np.asarray(bundle.U), bundle.tr_idx,
                                     cdir / "random_chronos2", pca_dim=PCA_DIM, device=device)
        del adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        meta = dict(fam=fam, backbone="random_chronos2", init_seed=RANDOM_INIT_SEED, pca_dim=PCA_DIM,
                    tokens_shape=list(tok.shape), global_shape=list(glb.shape),
                    fit_protocol="同口径：rng(42)≤4000健康训练窗拟合PCA，全量fp16缓存",
                    elapsed_sec=round(time.time() - t0, 1), argv=sys.argv)
        write_json(cdir / "random_chronos2.meta.json", meta)
        write_json(cdir / "random_chronos2.sha256.json",
                   {"random_chronos2.tokens.npy": sha256_of(cdir / "random_chronos2.tokens.npy"),
                    "random_chronos2.global.npy": sha256_of(cdir / "random_chronos2.global.npy")})
        ok2, why2 = cache_valid(fam)
        log(f"cache {fam} rebuilt valid={ok2} ({why2}) elapsed={meta['elapsed_sec']}s")
        rc = 0 if ok2 else 1
    finally:
        if rc != 0 and claim.exists():
            claim.unlink()
    return rc


# ---------------------------------------------------------------- validate + checklist
def verify_run(tag):
    """每训练位置验 .run.json + 权重/残差/指标三件哈希。"""
    runs = OUT / "runs"
    rj = runs / f"{tag}.run.json"
    if not (runs / f"{tag}.unit.csv").exists():
        return "pending", None
    if not rj.exists():
        return "no_runjson", None
    try:
        j = json.load(open(rj, encoding="utf-8"))
        for fn, h in j.get("sha256", {}).items():
            p = runs / fn
            if not p.exists() or sha256_of(p) != h:
                return "hash_mismatch", fn
        return "done", j.get("meta", {}).get("participating_params") or j.get("meta", {}).get("n_params")
    except Exception as e:
        return f"error:{e!r}", None


def mode_validate(args):
    import pandas as pd
    rows = []
    # 4 随机缓存有效性
    cache_status = {}
    for fam in FAMS:
        ok, why = cache_valid(fam)
        cache_status[fam] = dict(valid=ok, reason=why)
        log(f"cache {fam}: valid={ok} ({why})")
    write_json(OUT / "cache_status.json", cache_status)
    # 72 新臂位置（R/N/K/Q/V/M）
    all_arms = list(ARMS.keys()) + list(VM_ARMS.keys())
    for arm in all_arms:
        for fam in FAMS:
            for seed in SEEDS:
                tag = f"{fam}.{arm}_s{seed}"
                status, part = verify_run(tag)
                rows.append(dict(letter=ARM_LETTER[arm], arm=arm, family=fam, seed=seed,
                                 category="新增", status=status, participating_params=part,
                                 path=str(OUT / "runs" / f"{tag}.unit.csv")))
    # 48 复用参考位置 + 重建 reuse_manifest
    reused = OUT / "reused"
    manifest = []
    for method, (subdir, src_method) in REUSE_SOURCES.items():
        for fam in FAMS:
            for seed in SEEDS:
                tag = f"{fam}.{method}_s{seed}"
                rj = reused / f"{tag}.reuse.json"
                if rj.exists():
                    j = json.load(open(rj, encoding="utf-8"))
                    manifest.append(j)
                    st = "done" if j.get("metrics_match_source") else "mismatch"
                elif (reused / f"{tag}.unit.csv").exists():
                    st = "done_no_manifest"
                else:
                    st = "pending"
                rows.append(dict(letter="reuse", arm=method, family=fam, seed=seed,
                                 category="复用", status=st, participating_params=None,
                                 path=str(reused / f"{tag}.unit.csv")))
    if manifest:
        write_json(reused / "reuse_manifest.json", manifest)
        log(f"reuse_manifest rebuilt n={len(manifest)}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a4_checklist.csv", index=False)
    # 终态汇总
    new = df[df.category == "新增"]
    summ = new.groupby(["letter", "status"]).size().unstack(fill_value=0)
    log("72 新臂位置终态:\n" + summ.to_string())
    log(f"新臂完成 {int((new.status=='done').sum())}/72；复用完成 {int((df[df.category=='复用'].status=='done').sum())}/48")
    write_json(OUT / "a4_checklist_summary.json",
               dict(new_done=int((new.status == "done").sum()), new_total=len(new),
                    reuse_done=int((df[df.category == "复用"].status == "done").sum()),
                    cache_status=cache_status,
                    by_letter={l: int((new[new.letter == l].status == "done").sum()) for l in "RNKQVM"}))
    return 0


# ---------------------------------------------------------------- orchestrate V/M
def mode_orchestrate(args):
    gpus = [g.strip() for g in args.gpus.split(",")]
    wpg = args.workers_per_gpu
    for sub in ("runs", "markers", "markers/jobs", "logs", "logs/jobs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    claim = OUT / "markers" / "vm_orchestrator.claim"
    if not claim_file(claim):
        log("vm orchestrator already claimed, exit")
        return 0
    pidf = OUT / "markers" / "vm_orchestrator.pid"
    pidf.write_text(str(os.getpid()))
    write_json(OUT / "config_vm.json", dict(vm_arms=VM_ARMS, families=FAMS, seeds=SEEDS,
                                            protocol=PROTOCOL, m_target=M_TARGET_PARTICIPATING, m_tol=M_TOL,
                                            script=str(Path(__file__).resolve()),
                                            launched_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    # 默认等首批 orchestrate 完成；--no-wait 则立即在指定（闲）卡上并行跑 V/M
    if args.no_wait:
        log(f"no-wait: launch V/M 24 jobs immediately on gpus={gpus}")
    else:
        log("waiting for first-batch orchestrate_report.json ...")
        hb = {"n": 0}
        while not (OUT / "orchestrate_report.json").exists():
            time.sleep(20)
            hb["n"] += 1
            write_json(OUT / "markers" / "vm_heartbeat.json",
                       dict(pid=os.getpid(), phase="wait_first_batch", tick=hb["n"],
                            ts=time.strftime("%Y-%m-%d %H:%M:%S"),
                            first_batch_runs=len(list((OUT / "runs").glob("*.unit.csv")))))
            if hb["n"] > args.wait_timeout // 20:
                log("wait timeout, proceeding anyway")
                break
        log("first batch done → launch V/M 24 jobs")

    launch_table = []
    tbl_lock = threading.Lock()
    failures = []
    fail_lock = threading.Lock()
    done_count = {"n": 0}
    t0 = time.time()
    gpu_sems = {g: threading.Semaphore(wpg) for g in gpus}
    gpu_rr = {"i": 0}
    rr_lock = threading.Lock()
    py, script = sys.executable, str(Path(__file__).resolve())
    total = len(FAMS) * len(VM_ARMS) * len(SEEDS)

    def child_env(gpu):
        env = dict(os.environ)
        env.update(CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        return env

    def heartbeat(phase):
        write_json(OUT / "markers" / "vm_heartbeat.json",
                   dict(pid=os.getpid(), phase=phase, done=done_count["n"], total=total,
                        ts=time.strftime("%Y-%m-%d %H:%M:%S"), elapsed=round(time.time() - t0)))

    def train_job(fam, arm, seed):
        tag = f"{fam}.{arm}_s{seed}"
        if (OUT / "runs" / f"{tag}.unit.csv").exists():
            return ("skipped_exists", tag)
        cl = OUT / "markers" / "jobs" / f"{tag}.claim"
        if not claim_file(cl):
            return ("skipped_claim", tag)
        with rr_lock:
            gpu = gpus[gpu_rr["i"] % len(gpus)]
            gpu_rr["i"] += 1
        cmd = [py, script, "--mode", "run", "--fam", fam, "--arm", arm, "--seed", str(seed)]
        logf = OUT / "logs" / "jobs" / f"{tag}.log"
        with gpu_sems[gpu]:
            with open(logf, "w") as lf:
                p = subprocess.Popen(cmd, cwd=str(OUT), env=child_env(gpu), stdout=lf, stderr=subprocess.STDOUT)
                with tbl_lock:
                    launch_table.append(dict(kind="train_vm", tag=tag, gpu=gpu, pid=p.pid, log=str(logf), cmd=" ".join(cmd)))
                    write_json(OUT / "markers" / "vm_launch_report.json", launch_table)
                try:
                    rc = p.wait(timeout=args.job_timeout)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait(); rc = 124
        with fail_lock:
            done_count["n"] += 1
            if rc != 0:
                failures.append(dict(job=tag, gpu=gpu, exit=rc, log=str(logf)))
                if cl.exists():
                    cl.unlink()
            heartbeat("running")
            if done_count["n"] % 4 == 0 or rc != 0:
                log(f"{done_count['n']}/{total} {tag} gpu{gpu} exit={rc} elapsed={round(time.time()-t0)}s")
        return (rc, tag)

    jobs = [(f, a, s) for f in FAMS for a in VM_ARMS for s in SEEDS]
    jobs.sort(key=lambda j: (-FAM_SIZE[j[0]], j[1], j[2]))
    log(f"vm orchestrate: {total} V/M jobs gpus={gpus} workers/gpu={wpg}")
    with cf.ThreadPoolExecutor(max_workers=32) as ex:
        futs = [ex.submit(train_job, f, a, s) for f, a, s in jobs]
        for fu in cf.as_completed(futs):
            try:
                fu.result()
            except Exception as e:
                with fail_lock:
                    failures.append(dict(job="thread_exception", gpu="-", exit=repr(e), log=""))
    import pandas as pd
    pd.DataFrame(failures, columns=["job", "gpu", "exit", "log"]).to_csv(OUT / "vm_parallel_failed.csv", index=False)
    log(f"VM ALL DONE elapsed={round(time.time()-t0)}s failures={len(failures)}")
    if not args.no_merge:
        base.mode_merge(args)          # 重汇总（含 V/M）
        mode_validate(args)            # 完整性 + 72 位置终态清单
    write_json(OUT / "vm_orchestrate_report.json",
               dict(elapsed_sec=round(time.time() - t0), failures=failures,
                    finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    return 2 if failures else 0


def main():
    if not ("--mode" in sys.argv and sys.argv[sys.argv.index("--mode")+1:] == ["validate"]):
        print("A4 1226 closed: 48 primary + 24 VM + 48 reused. No restart. See markers/verified_final.json.")
        return
    ap = argparse.ArgumentParser(description="V/M 接续臂 + 校验 + 72 位置清单（独立）")
    ap.add_argument("--mode", choices=["orchestrate", "run", "cache", "validate"], default="orchestrate")
    ap.add_argument("--fam", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--workers-per-gpu", type=int, default=3)
    ap.add_argument("--job-timeout", type=int, default=5400)
    ap.add_argument("--wait-timeout", type=int, default=14400)
    ap.add_argument("--no-wait", action="store_true", help="立即在指定闲卡并行跑 V/M，不等首批")
    ap.add_argument("--no-merge", action="store_true", help="末尾不汇总/校验（避免与首批 merge 竞争），稍后统一做")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fn = dict(orchestrate=mode_orchestrate, run=mode_run, cache=mode_cache, validate=mode_validate)[args.mode]
    sys.exit(fn(args))


if __name__ == "__main__":
    main()
