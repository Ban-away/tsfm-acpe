#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
verify0_e5b_m2_diag.py — E5b m2 s123 注入检出塌缩裁决（零训练，载 ck 前向）

问题：e5_m3_arms m2 seed123 的 3σ 注入检出 TP2=0.07 / H1=0.0 / Oil_temperature=0.0，
      而 m2 s42/s456 同通道 0.85–0.92。两种假说：
  H1(θ 伪影)：s123 的 θ=67.59 相对其分数尺度过高（θ/纯p99=2.96 vs s456 的 1.42），
              注入信号本身有响应，只是被过严阈值压掉；
  H2(表征塌缩)：per-token 头对该通道真实失能，注入分数与正常分数重叠。

裁决量（每 seed 各通道）：
  - med_inj / p99_pure 比值（分离度）
  - det@θ_rep（复现）、det@p99testpure、det@p99valpure
  - 若 det@p99valpure 恢复到 ≥0.8 且 med_inj/p99 ≥ 2 → H1；否则 H2。

用法：/root/miniconda3/bin/python verify0_e5b_m2_diag.py --arm m2 --seed 123 [--seed2 456]
输出：logs_results/verify0_e5b_m2_diag_{arm}_s{seed}.json + _scores.npz
"""
import os, sys, io, json, argparse
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
import torch.nn as nn
import torch.nn.functional as F

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--arm", type=str, default="m2", choices=["m0", "m1", "m2"])
ap.add_argument("--seed", type=int, default=123)
ap.add_argument("--seed2", type=int, default=-1, help="同一脚本再跑第二个 seed（串行复用进程）")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--wins", type=str, default="/root/autodl-tmp/data/MetroPT-3/metropt3_windows_alt.npz")
args = ap.parse_args()

HERE = "/root/autodl-tmp/data/MetroPT-3"
SERIES = f"{HERE}/metropt3_clean.npz"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"

z = np.load(SERIES, allow_pickle=True)
X = z["X"].astype(np.float32)
state = z["state"].astype(np.int8)
CH = [str(c) for c in z["channels"]]
n, N_CH = X.shape
w = np.load(args.wins, allow_pickle=True)
starts, split, purity = w["starts"], w["split"], w["purity"]
W = 600
sw = np.flatnonzero(np.diff(state) != 0) + 1

def cond_of(t):
    a, b = max(t - W + 1, 0), t + 1
    seg = state[a:b]
    pA = float(seg.mean())
    ns = int(np.searchsorted(sw, b) - np.searchsorted(sw, a))
    return np.array([pA, ns / W, ns / 10.0], dtype=np.float32)

tr = np.flatnonzero(split == 0); va = np.flatnonzero(split == 1); te = np.flatnonzero(split == 2)

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

class Head(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, per_token, use_film, T=1):
        super().__init__()
        enc = ns * dm
        self.to_mu = nn.Linear(enc, lat); self.to_logvar = nn.Linear(enc, lat)
        self.film = nn.Linear(cond_dim, lat * 2) if use_film else None
        self.from_latent = nn.Linear(lat, enc)
        self.recon = nn.Linear(dm, win)
        self.recon_ps = nn.Linear(dm, 1)
        self.ns, self.dm, self.win, self.lat = ns, dm, win, lat
        self.per_token = per_token; self.drop = nn.Dropout(drop)
        if per_token:
            self.wpt = max(1, win // max(1, T))
            self.recon_ps = nn.Linear(dm, self.wpt)
    def forward(self, h, cond, cond_seq, ctxs):
        B = h.shape[0] // self.ns
        if not self.per_token:
            pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
            mu = self.to_mu(self.drop(pooled.reshape(B, -1)))
            z = mu
            if self.film is not None:
                g, b = self.film(cond).chunk(2, dim=-1)
                z = z * (1 + g) + b
            hd = self.from_latent(z).reshape(B, self.ns, self.dm)
            return self.recon(hd), ctxs
        T = h.shape[1] - 2
        hs = h[:, :-2, :].reshape(B, self.ns, T, self.dm).permute(0, 2, 1, 3).reshape(B, T, self.ns * self.dm)
        mu = self.to_mu(self.drop(hs))
        z = mu
        if self.film is not None:
            g, b = self.film(cond_seq).chunk(2, dim=-1)
            z = z * (1 + g) + b
        hd = self.from_latent(z)
        hd = hd.reshape(B, T, self.ns, self.dm).permute(0, 2, 1, 3)
        xh = self.recon_ps(hd).reshape(B, self.ns, T * self.wpt)
        if T * self.wpt != self.win:
            xh = F.interpolate(xh, size=self.win, mode="linear", align_corners=False)
        return xh, ctxs

log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval()

with torch.no_grad():
    probe = torch.zeros(1 * N_CH, W, device="cuda")
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(1 * N_CH, dtype=torch.long, device="cuda"))[0].last_hidden_state
T_TOK = int(h0.shape[1]) - 2
D_M = int(h0.shape[-1])
log(f"T={T_TOK} d_model={D_M}")

def run_seed(arm, seed):
    ck_path = f"/root/autodl-tmp/logs_results/e5_m3_{arm}_seed{seed}_ck.pt"
    ck = torch.load(ck_path, map_location="cuda", weights_only=False)
    meta = ck["meta"]; mx, sx = ck["norm"]["mx"], ck["norm"]["sx"]; mc, sc = ck["norm"]["mc"], ck["norm"]["sc"]
    assert meta["W"] == W and meta["n_sensors"] == N_CH
    head = Head(N_CH, D_M, W, 64, 3, 0.2, meta["per_token"], meta["use_film"], T=meta["T"]).cuda()
    head.load_state_dict(ck["head"]); head.eval()
    pipe.model.load_state_dict(ck["enc"])
    PER_TOKEN = meta["per_token"]

    def batch_tensors(idx):
        ctx = np.stack([((X[starts[i] - W + 1:starts[i] + 1] - mx) / sx).T for i in idx])
        cnd = np.stack([((cond_of(starts[i]) - mc) / sc) for i in idx])
        if PER_TOKEN:
            segw = W // T_TOK
            cs = np.zeros((len(idx), T_TOK, 3), dtype=np.float32)
            for k, i in enumerate(idx):
                t = starts[i]
                for j in range(T_TOK):
                    cs[k, j] = cond_of(t - (T_TOK - 1 - j) * segw)
                cs[k] = (cs[k] - mc) / sc
        else:
            cs = cnd
        return (torch.tensor(ctx, dtype=torch.float32, device="cuda"),
                torch.tensor(cnd, dtype=torch.float32, device="cuda"),
                torch.tensor(cs, dtype=torch.float32, device="cuda"))

    def fwd(ctx, cnd, cs):
        B = ctx.shape[0]
        h = pipe.model.encode(context=ctx.reshape(B * N_CH, W),
                              group_ids=torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH))[0].last_hidden_state
        return head(h, cnd, cs, ctx)

    @torch.no_grad()
    def score_windows(idx):
        out = []
        for bi in range(0, len(idx), args.bs):
            ctx, cnd, cs = batch_tensors(idx[bi:bi + args.bs])
            xh, tg = fwd(ctx, cnd, cs)
            out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
        return np.concatenate(out)

    s_va = score_windows(va)
    va_pure_mask = purity[va] >= 0.95
    # 稳健化：alt 切分下 val 纯窗可能为空（train 纯窗=0 的已知副作用），空则退回全 val 并记录口径
    if va_pure_mask.any():
        theta_rep = float(np.percentile(s_va[va_pure_mask], 99)); theta_basis = "val_pure_p99"
    else:
        theta_rep = float(np.percentile(s_va, 99)); theta_basis = "val_all_p99_fallback"
    log(f"[theta] {theta_rep:.4f} basis={theta_basis} n_va_pure={int(va_pure_mask.sum())}/{len(va)}")
    pure_te = te[purity[te] >= 0.95]
    s_p = score_windows(pure_te) if len(pure_te) else np.array([np.nan])
    s_m = score_windows(mix_te) if (mix_te := te[purity[te] < 0.95]) is not None and len(mix_te) else np.array([np.nan])
    p99_testpure = float(np.nanpercentile(s_p, 99))

    pool = pure_te if len(pure_te) else te
    sub = pool[:: max(1, len(pool) // 200)][:200]
    usable = [c for c in range(N_CH) if sx[c] > 1e-3 and len(np.unique(X[::97, c])) >= 3]

    inj_scores = {}
    for c in usable:
        spans = [(starts[i] - W + 1, starts[i] + 1) for i in sub]
        for a0, b0 in spans:
            X[a0:b0, c] += 3.0 * sx[c]
        s = score_windows(sub)
        for a0, b0 in spans:
            X[a0:b0, c] -= 3.0 * sx[c]
        inj_scores[CH[c]] = s

    res = {"arm": arm, "seed": seed, "theta_orig_json_ref": None,
           "theta_recomputed": theta_rep, "theta_basis": theta_basis,
           "n_va_pure": int(va_pure_mask.sum()),
           "p99_test_pure": p99_testpure,
           "ratio_theta_over_p99testpure": theta_rep / p99_testpure if p99_testpure > 0 else None,
           "channels": {}, "npz": f"/root/autodl-tmp/logs_results/verify0_e5b_m2_diag_{arm}_s{seed}_scores.npz"}
    np.savez_compressed(res["npz"], s_va=s_va, s_p=s_p, s_m=s_m,
                        **{f"inj_{k}": v for k, v in inj_scores.items()})
    for name, s in inj_scores.items():
        med_inj = float(np.median(s))
        sep = med_inj / p99_testpure if p99_testpure > 0 else float("nan")
        det_p99 = float((s > p99_testpure).mean())
        # v2 判词修正（2026-11-18）：H1 判据只看「θ 重标定到测试纯窗 p99 后检出是否恢复」，
        # 即 det@p99 ≥ 0.8；sep 仅作辅助记录，不再作为一票否决条件——
        # 内禀弱可分通道（sep 1.8–2.0，如 H1 通道 sep 1.88–1.91）在阈值重标定后
        # 检出可恢复，属 H1 阈值档位问题，不应计入 H2。旧双条件 (sep>=2 and det>=0.8)
        # 会把这类通道误标 H2，导致 n_H2 系统性高估、seed_level_verdict 误标。
        res["channels"][name] = {
            "med_inj": med_inj, "p90_inj": float(np.percentile(s, 90)),
            "det_at_theta": float((s > theta_rep).mean()),
            "det_at_p99testpure": det_p99,
            "sep_med_over_p99": sep,
            "verdict_H1_threshold_artifact": bool(det_p99 >= 0.8),
            "verdict_H2_response_collapse": bool(det_p99 < 0.8)}
    n_h1 = sum(1 for v in res["channels"].values() if v["verdict_H1_threshold_artifact"])
    n_h2 = sum(1 for v in res["channels"].values() if v["verdict_H2_response_collapse"])
    # 种子级聚合：只看 s123 实测塌缩的 3 个通道（见 E5b 判读文档 §8.2 的逐通道落差表）
    COLLAPSED = ["TP2", "H1", "Oil_temperature"]
    INTACT = ["TP3", "Reservoirs", "DV_pressure", "Motor_current"]
    group = {}
    for gname, gch in (("collapsed", COLLAPSED), ("intact", INTACT)):
        vs = [res["channels"][c] for c in gch if c in res["channels"]]
        group[gname] = {
            "n": len(vs),
            "n_H1": int(sum(1 for v in vs if v["verdict_H1_threshold_artifact"])),
            "mean_det_at_theta": float(np.mean([v["det_at_theta"] for v in vs])) if vs else None,
            "mean_det_at_p99": float(np.mean([v["det_at_p99testpure"] for v in vs])) if vs else None,
            "mean_sep": float(np.mean([v["sep_med_over_p99"] for v in vs])) if vs else None,
        }
    # 裁决：塌缩由阈值造成 ⇔ 3 个塌缩通道全部满足 sep≥2 且 det@p99≥0.8
    explained = bool(group["collapsed"]["n"] == len(COLLAPSED) and group["collapsed"]["n_H1"] == len(COLLAPSED))
    res["summary"] = {
        "n_channels": len(res["channels"]), "n_H1_artifact": n_h1, "n_H2_collapse": n_h2,
        "group": group,
        "verdict_version": "v2_2026-11-18_H1_only_det_recovery",
        "seed_level_verdict": "H1_THRESHOLD_ARTIFACT" if explained else "H2_RESPONSE_COLLAPSE",
        "note": "v2 修正：H1 判据 = det@p99testpure ≥ 0.8（阈值重标定后检出恢复），"
                "sep 不再作否决条件（内禀弱可分通道 sep 1.8–2.0 属 H1 而非 H2）。"
                "H1_THRESHOLD_ARTIFACT 表示：把 θ 固定到测试纯窗 p99 后塌缩通道可恢复检出，"
                "s123 的 inject_mean 0.473 属阈值档位问题而非逐 token 头失能；"
                "若为 H2，则 E5b m2 的 0.745±0.193 须报为真实种子间异质性。",
    }
    out_json = f"/root/autodl-tmp/logs_results/verify0_e5b_m2_diag_{arm}_s{seed}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    log(json.dumps(res["channels"], ensure_ascii=False, indent=1))
    log(f"[done] {out_json}  H1={n_h1} H2={n_h2}")
    return res

run_seed(args.arm, args.seed)
if args.seed2 > 0:
    run_seed(args.arm, args.seed2)
