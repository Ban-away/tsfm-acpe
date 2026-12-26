# -*- coding: utf-8 -*-
"""Offline inference interventions on FROZEN E8 A4 weights (CPU-only, no parameter updates).
Same forward batch, change ONE inference component at a time:
  baseline    : faithful A4 (must reproduce archived residual, rtol<=1e-6)
  sign_zero   : zero the signed value branch (neg_gain contribution removed), keep v_pos
  no_decay    : remove the -alpha*dt_grid time-decay term (use_asym_kernel path skipped)
  attn_uniform: replace attention weights by uniform 1/(P*C), KEEP both value projections
Mechanism-direction diagnostic only; NOT used to re-select thresholds (frozen P99 calibration).
Read-only sources: gemini_exp_1225 prepared/cache/e8_champions. Output: auditor_cpu/interventions.
"""
import os, sys, json, math, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(1)
GEM = Path("/root/autodl-tmp/gemini_exp_1225")
sys.path.insert(0, str(GEM / "code"))
from src.data.dataset import load_prepared
from src.models.attention_physics import PhysicsCrossAttentionHead
from src.eval.metrics import evaluate_residuals_by_unit
from scripts._common import select_val_subset

A4_CFG = dict(use_subpatch_d=True, use_multi_query=True, use_asym_kernel=True, use_signed_value=True, use_zero_gate=False)
FAMS = ["DS02", "DS04", "HPC", "HPTLPT"]; SEEDS = [42, 123, 789]
MODES = ["baseline", "sign_zero", "no_decay", "attn_uniform"]
OUT = Path("/root/autodl-tmp/a4_verify_1226/auditor_cpu/interventions"); OUT.mkdir(parents=True, exist_ok=True)
CH = Path("/root/autodl-tmp/a4_verify_1226/auditor_cpu"); CH.mkdir(parents=True, exist_ok=True)
LOG = open(CH / "intervene.log", "a", buffering=1)
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n")

def forward_replicate(m, D, C_dyn, h_tokens, mode):
    """Exact replica of PhysicsCrossAttentionHead.forward for use_zero_gate=False (A4)."""
    b = C_dyn.size(0)
    tok = C_dyn.new_zeros(b, m.n_patches, m.n_cond, m.d_model)
    if m.use_tsfm and h_tokens is not None and m.tsfm_proj is not None:
        tok = tok + m.tsfm_proj(m._align_tsfm_tokens(h_tokens, b))
    if m.use_subpatch_d and m.sub_proj is not None:
        d_pc = D.reshape(b, m.n_patches, m.n_cond, -1); tok = tok + m.sub_proj(d_pc)
    tok = m.kv_norm(tok).reshape(b, m.n_patches * m.n_cond, m.d_model)
    k = m.k_proj(tok).reshape(b, -1, m.n_heads, m.d_head).transpose(1, 2)
    v_pos = m.v_pos(tok).reshape(b, -1, m.n_heads, m.d_head).transpose(1, 2)
    v_neg = (m.v_neg(tok).reshape(b, -1, m.n_heads, m.d_head).transpose(1, 2)
             if (m.use_signed_value and m.v_neg is not None) else None)
    q_dyn = m.q_mod(C_dyn)[:, None, :]
    if m.use_multi_query and m.q_resp is not None:
        q_base = m.q_resp[None, :, :] + q_dyn
    else:
        q_base = (m.q_shared[None, :, :] + q_dyn).expand(b, m.n_resp, m.d_model)
    q = q_base.reshape(b, m.n_resp, m.n_heads, m.d_head).transpose(1, 2)
    logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(m.d_head)
    c_bias = m.cond_bias[:, :, None, :].expand(m.n_heads, m.n_resp, m.n_patches, m.n_cond)
    logits = logits + c_bias.reshape(1, m.n_heads, m.n_resp, -1)
    if mode != "no_decay" and m.use_asym_kernel:
        alpha = F.softplus(m.alpha_net(C_dyn)).view(b, m.n_resp, m.n_heads).transpose(1, 2)
        logits = logits - alpha[..., None] * m.dt_grid[None, None, None, :]
    attn_pos = logits.softmax(dim=-1)
    if mode == "attn_uniform":
        attn_pos = torch.full_like(attn_pos, 1.0 / attn_pos.size(-1))
    out_feat = torch.matmul(attn_pos, v_pos)
    if v_neg is not None and mode != "sign_zero":
        signed_w = torch.tanh(logits) * attn_pos
        out_feat = out_feat + m.neg_gain[None, ..., :] * torch.matmul(signed_w, v_neg)
    out_feat = out_feat.transpose(1, 2).reshape(b, m.n_resp, m.d_model)
    preds = [m.resp_heads[r](torch.cat([out_feat[:, r, :], C_dyn], dim=1)) for r in range(m.n_resp)]
    pred = torch.cat(preds, dim=1) + m.direct_dyn(C_dyn[:, m.n_cond:])
    return pred

@torch.no_grad()
def run_mode(m, D, C_dyn, HT, mode, bs=1024):
    outs = []
    for i in range(0, len(D), bs):
        outs.append(forward_replicate(m, D[i:i+bs], C_dyn[i:i+bs], HT[i:i+bs], mode).cpu().numpy())
    return np.vstack(outs).astype(np.float32)

def main():
    t0 = time.time()
    all_units = []; verify = []
    for fam in FAMS:
        bundle = load_prepared(GEM / "prepared" / fam)
        ev = np.r_[bundle.va_idx, bundle.te_idx]
        tokens = np.load(GEM / "cache" / fam / "chronos2.tokens.npy", mmap_mode="r")
        D = torch.from_numpy(np.asarray(bundle.D[ev], dtype=np.float32))
        C_dyn = torch.from_numpy(np.asarray(bundle.C_dyn[ev], dtype=np.float32))
        HT = torch.from_numpy(np.asarray(tokens[ev], dtype=np.float32))
        res_sy_ev = np.asarray(bundle.res_sy[ev], dtype=np.float64)
        scale = bundle.scale.astype(np.float64)
        info_ev = bundle.info[ev]; dyn_ev = bundle.dyn[ev]; secs_ev = bundle.secs[ev]; he_ev = bundle.half_early[ev]
        log(f"[{fam}] N_ev={len(ev)} tokens={tokens.shape} dyn_healthy={int((dyn_ev & (info_ev[:,3]!=0) & (info_ev[:,0]==2)).sum())}")
        for seed in SEEDS:
            tag = f"{fam}.A4_plusDQKS_s{seed}"
            ck = torch.load(GEM / "e8_champions" / f"{tag}.pt", map_location="cpu", weights_only=False)
            m = PhysicsCrossAttentionHead(in_tsfm_dim=32, d_model=128, n_heads=4, cdyn_dim=bundle.C_dyn.shape[1], **A4_CFG)
            m.load_state_dict(ck["weights"]); m.eval()
            archived = np.load(GEM / "e8_champions" / f"{tag}.res.npy").astype(np.float64)
            for mode in MODES:
                pred = run_mode(m, D, C_dyn, HT, mode)
                res = (res_sy_ev - pred.astype(np.float64) * scale[None, :]).astype(np.float32)
                if mode == "baseline":
                    md = float(np.abs(res.astype(np.float64) - archived).max())
                    rd = float(np.abs(res.astype(np.float64) - archived).max() / (np.abs(archived).max() + 1e-12))
                    verify.append(dict(family=fam, seed=seed, max_abs_diff=md, rel_diff=rd, n_params=int(sum(p.numel() for p in m.parameters()))))
                    log(f"  {tag} baseline max_abs_diff={md:.3e} rel={rd:.3e} (archived match)")
                    assert md < 1e-4, f"baseline mismatch {tag} {md}"
                df = evaluate_residuals_by_unit(fam, f"A4_{mode}", seed, res, info_ev, dyn_ev, secs_ev, he_ev)
                df.to_csv(OUT / f"{tag}.{mode}.unit.csv", index=False)
                all_units.append(df)
            del m
        del D, C_dyn, HT, tokens
    units = pd.concat(all_units, ignore_index=True)
    units.to_csv(OUT / "intervention_units.csv", index=False)
    pd.DataFrame(verify).to_csv(OUT / "baseline_verify.csv", index=False)
    # seed -> unit -> family two-level equal weight
    per_unit = units.groupby(["family", "method", "unit"], as_index=False).mean(numeric_only=True)
    fam_tbl = per_unit.drop(columns=["unit", "seed"], errors="ignore").groupby(["family", "method"], as_index=False).mean(numeric_only=True)
    fam_tbl.to_csv(OUT / "intervention_by_family.csv", index=False)
    cols = ["err", "dynerr", "lowerr", "earlyauc_p1", "lateauc_p1", "fp100", "by10", "clean10", "dynfpr", "dyn_fp_share", "dyn_win_share"]
    cols = [c for c in cols if c in fam_tbl.columns]
    piv = fam_tbl.pivot(index="family", columns="method", values=cols)
    piv.to_csv(OUT / "intervention_pivot.csv")
    # delta vs baseline (candidate - baseline; for error/fp negative=better)
    base = fam_tbl[fam_tbl.method == "A4_baseline"].set_index("family")
    rows = []
    for mode in ["sign_zero", "no_decay", "attn_uniform"]:
        cur = fam_tbl[fam_tbl.method == f"A4_{mode}"].set_index("family")
        for fam in FAMS:
            for c in cols:
                rows.append(dict(family=fam, intervention=mode, metric=c, baseline=float(base.loc[fam, c]), intervened=float(cur.loc[fam, c]), delta=float(cur.loc[fam, c] - base.loc[fam, c])))
    pd.DataFrame(rows).to_csv(OUT / "intervention_delta.csv", index=False)
    log("DONE elapsed_sec=%.1f" % (time.time() - t0))
    log("baseline max_abs_diff overall=%.3e" % max(v["max_abs_diff"] for v in verify))
    # console summary of dynerr / lateauc_p1 / fp100 deltas
    dd = pd.DataFrame(rows)
    for c in ["dynerr", "lateauc_p1", "fp100", "clean10"]:
        log("== delta " + c + " ==")
        log(dd[dd.metric == c].pivot(index="family", columns="intervention", values="delta").to_string())

if __name__ == "__main__":
    main()
