#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
e5_arms_sd.py — E5 三臂**逐窗分数落盘**（纯前向，零训练）

目的：现有 e5_arms.py 只落 FPR@单点(P99) 与均值。论文"尺度可迁移性"主张
      需要**阈值档位敏感性**证据（P90/P95/P99 是否同向），故把测试/验证集的
      逐窗重建分数全部落盘为 npz，离线任意重算阈值。

做法：读 e5_arms.py 产出的 *_ck.pt（含 head / enc / 归一化统计 / meta），
      重建同一网络结构后**只做前向**，导出：
        s_val_pure / s_te_pure / s_te_mixed 的逐窗分数 + purity
      并在三档阈值（val 纯窗 P90/P95/P99）下同时给 FPR。

用法：
  python e5_arms_sd.py --ck logs_results/e5_m1_seed42_ck.pt --out logs_results/e5_sd_m1_s42.npz
"""
import os, sys, io, json, time, argparse
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
import torch.nn as nn
import torch.nn.functional as F


def log(m): print(m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--ck", type=str, required=True)
ap.add_argument("--out", type=str, default="")
ap.add_argument("--bs", type=int, default=16)
args = ap.parse_args()

HERE = "/root/autodl-tmp/data/metropt2022"
SERIES = f"{HERE}/metropt2022_clean.npz"
WINS = f"{HERE}/metropt2022_windows.npz"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = args.out or args.ck.replace("_ck.pt", "_sd.npz")

ck = torch.load(args.ck, map_location="cpu", weights_only=False)
norm, meta = ck["norm"], ck["meta"]
mx, sx = np.asarray(norm["mx"]), np.asarray(norm["sx"])
mc, sc = np.asarray(norm["mc"]), np.asarray(norm["sc"])
W = int(meta["W"]); NS = int(meta["n_sensors"])
ARM = meta["arm"]; PER_TOKEN = bool(meta["per_token"]); USE_FILM = bool(meta["use_film"])
T_TOK = int(meta["T"]); CH = [str(c) for c in meta["channels"]]
LAT = int(ck["head"]["to_mu.weight"].shape[0])
log(f"ck={os.path.basename(args.ck)} arm={ARM} W={W} ns={NS} T={T_TOK} lat={LAT} per_token={PER_TOKEN}")

# ===== 数据 =====
z = np.load(SERIES, allow_pickle=True)
X = z["X"].astype(np.float32)
state = z["state"].astype(np.int8)
w = np.load(WINS, allow_pickle=True)
starts, split, purity = w["starts"], w["split"], w["purity"]
sw = np.flatnonzero(np.diff(state) != 0) + 1


def cond_of(t):
    a, b = max(t - W + 1, 0), t + 1
    seg = state[a:b]
    pA = float(seg.mean())
    ns = int(np.searchsorted(sw, b) - np.searchsorted(sw, a))
    return np.array([pA, ns / W, ns / 10.0], dtype=np.float32)


va = np.flatnonzero(split == 1); te = np.flatnonzero(split == 2)

# ===== 模型 =====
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
            zz = mu
            if self.film is not None:
                g, b = self.film(cond).chunk(2, dim=-1)
                zz = zz * (1 + g) + b
            hd = self.from_latent(zz).reshape(B, self.ns, self.dm)
            return self.recon(hd), ctxs
        T = h.shape[1] - 2
        hs = h[:, :-2, :].reshape(B, self.ns, T, self.dm).permute(0, 2, 1, 3).reshape(B, T, self.ns * self.dm)
        mu = self.to_mu(self.drop(hs))
        zz = mu
        if self.film is not None:
            g, b = self.film(cond_seq).chunk(2, dim=-1)
            zz = zz * (1 + g) + b
        hd = self.from_latent(zz)
        hd = hd.reshape(B, T, self.ns, self.dm).permute(0, 2, 1, 3)
        xh = self.recon_ps(hd).reshape(B, self.ns, T * self.wpt)
        if T * self.wpt != self.win:
            xh = F.interpolate(xh, size=self.win, mode="linear", align_corners=False)
        return xh, ctxs


pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(ck["enc"])
pipe.model.eval()

with torch.no_grad():
    probe = torch.zeros(NS, W, device="cuda")
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(NS, dtype=torch.long, device="cuda"))[0].last_hidden_state
D_M = int(h0.shape[-1])
T_TOK2 = int(h0.shape[1]) - 2
if T_TOK2 != T_TOK:
    log(f"[WARN] ck T={T_TOK} 与当前 encode T={T_TOK2} 不一致，用 ck 值")
head = Head(NS, D_M, W, LAT, 3, 0.2, PER_TOKEN, USE_FILM, T=T_TOK).cuda()
head.load_state_dict(ck["head"])
head.eval()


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
        cs = (cs - mc) / sc
    else:
        cs = cnd
    return (torch.tensor(ctx, dtype=torch.float32, device="cuda"),
            torch.tensor(cnd, dtype=torch.float32, device="cuda"),
            torch.tensor(np.ascontiguousarray(cs), dtype=torch.float32, device="cuda"))


@torch.no_grad()
def score_windows(idx):
    out = []
    for bi in range(0, len(idx), args.bs):
        ctx, cnd, cs = batch_tensors(idx[bi:bi + args.bs])
        B = ctx.shape[0]
        h = pipe.model.encode(context=ctx.reshape(B * NS, W),
                              group_ids=torch.repeat_interleave(torch.arange(B, device="cuda"), NS))[0].last_hidden_state
        xh, tg = head(h, cnd, cs, ctx)
        out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
    return np.concatenate(out) if out else np.array([], dtype=np.float32)


t0 = time.time()
va_p = va[purity[va] >= 0.95]
s_va_p = score_windows(va_p)
log(f"  val pure 窗 {len(va_p):,} 前向完成 ({time.time()-t0:.0f}s)")

te_p = te[purity[te] >= 0.95]; te_m = te[purity[te] < 0.95]
s_te_p = score_windows(te_p)
s_te_m = score_windows(te_m)
log(f"  test pure {len(te_p):,} / mixed {len(te_m):,} 前向完成 ({time.time()-t0:.0f}s)")

# 三档阈值
tab = {}
for q in (90, 95, 99):
    th = float(np.percentile(s_va_p, q))
    tab[f"P{q}"] = {"theta": th,
                    "fpr_pure": float((s_te_p > th).mean()),
                    "fpr_mixed": float((s_te_m > th).mean()),
                    "ratio_fpr": float(((s_te_m > th).mean() + 1e-9) / ((s_te_p > th).mean() + 1e-9))}

res = {"arm": ARM, "ck": os.path.basename(args.ck), "W": W,
       "n_val_pure": int(len(va_p)), "n_te_pure": int(len(te_p)), "n_te_mixed": int(len(te_m)),
       "score_mean_val_pure": float(np.mean(s_va_p)),
       "score_mean_te_pure": float(np.mean(s_te_p)), "score_mean_te_mixed": float(np.mean(s_te_m)),
       "ratio_mean_mixed_over_pure": float(np.mean(s_te_m) / (np.mean(s_te_p) + 1e-12)),
       "thresholds": tab, "elapsed_s": time.time() - t0}

np.savez_compressed(OUT,
                    s_val_pure=s_va_p.astype(np.float32), purity_val_pure=purity[va_p].astype(np.float32),
                    s_te_pure=s_te_p.astype(np.float32), purity_te_pure=purity[te_p].astype(np.float32),
                    s_te_mixed=s_te_m.astype(np.float32), purity_te_mixed=purity[te_m].astype(np.float32),
                    meta=json.dumps(res, ensure_ascii=False))
log("  " + json.dumps(tab, ensure_ascii=False))
log(f"[done] {OUT}  ({time.time()-t0:.0f}s)")
