#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
e5_arms.py — MetroPT-2022（真实设备 1 Hz）三臂对照：M0 / M1 / M2

对应 ChatGPT 评审 E5（真实数据）与模型矩阵 M0–M2：
  m0  无条件，全局归一化                          （= M0）
  m1  窗级 FiLM，cond = 窗内运行状态构成            （= M1 静态 FiLM）
  m2  逐 patch FiLM，cond = 每个 patch 段的状态构成  （= M2 动态 FiLM）

唯一的臂间差异是**条件化方式**，其余（Chronos-2 编码器、自重构目标、损失、阈值口径）完全一致。

条件定义（无外部工况量，用运行状态构成，即评审所说的"运行状态识别"）：
  cond = [pA, switch_rate, nseg/10]
    pA           窗内 mode-A（COMP=1）时间占比
    switch_rate  窗内状态切换次数 / W
    nseg/10      窗内状态段数 / 10
  这三个量完整刻画"单窗含多种运行状态"的程度，正是混合工况的量化。

评估（全部按 pure/mixed 分层，对应评审的 Mixed-FPR）：
  - FPR@θ（θ = val 纯窗 P99）
  - 注入检出率（shift 3σ / drift / step），只作用于纯窗
  - 分数均值：pure vs mixed（检验混合窗是否误报源）

用法：
  python e5_arms.py --arm m1 --ep 40 [--smoke]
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
ap.add_argument("--arm", type=str, default="m1", choices=["m0", "m1", "m2"])
ap.add_argument("--ep", type=int, default=40)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--acc", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--per-epoch", type=int, default=2048, help="每 epoch 随机采样窗数")
ap.add_argument("--drop", type=float, default=0.2)
ap.add_argument("--latent", type=int, default=64)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", type=str, default="")
ap.add_argument("--wins", type=str, default="")
args = ap.parse_args()

HERE = "/root/autodl-tmp/data/MetroPT-3"
SERIES = f"{HERE}/metropt3_clean.npz"
WINS = args.wins or f"{HERE}/metropt3_windows.npz"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = args.out or f"/root/autodl-tmp/logs_results/e5_m3_{args.arm}_seed{args.seed}.json"
if args.smoke:
    args.ep = 1; args.per_epoch = 96; OUT = OUT.replace(".json", "_smoke.json")
    log("[SMOKE] 仅验证管线，不产出结论")

torch.manual_seed(args.seed); np.random.seed(args.seed)

# ===== 数据 =====
z = np.load(SERIES, allow_pickle=True)
X = z["X"].astype(np.float32)                 # (n, 9)
state = z["state"].astype(np.int8)            # 0/1
CH = [str(c) for c in z["channels"]]
n, N_CH = X.shape
w = np.load(WINS, allow_pickle=True)
starts, split, purity = w["starts"], w["split"], w["purity"]
W = 600
log(f"序列 {n:,}×{N_CH}，窗 {len(starts):,}（W={W}）")

# 状态切换点（用于 cond 与注入）
sw = np.flatnonzero(np.diff(state) != 0) + 1


def cond_of(t):
    """窗 t（含）向前 W 点：返回 [pA, switch_rate, nseg/10]"""
    a, b = max(t - W + 1, 0), t + 1   # 修复 per-token 早窗负索引空切片 NaN (2026-11-17)
    seg = state[a:b]
    pA = float(seg.mean())
    ns = int(np.searchsorted(sw, b) - np.searchsorted(sw, a))
    return np.array([pA, ns / W, ns / 10.0], dtype=np.float32)


tr = np.flatnonzero(split == 0); va = np.flatnonzero(split == 1); te = np.flatnonzero(split == 2)
if args.smoke:
    tr, va, te = tr[:200], va[::40][:60], te[::80][:40]

# 归一化：训练窗采样
samp = np.random.choice(tr, min(3000, len(tr)), replace=False)
Xs = np.concatenate([X[starts[i] - W + 1:starts[i] + 1] for i in samp])
mx, sx = Xs.mean(0), Xs.std(0) + 1e-6
Cs = np.stack([cond_of(starts[i]) for i in samp])
mc, sc = Cs.mean(0), Cs.std(0) + 1e-6
log(f"归一化统计来自 {len(samp)} 个训练窗")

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
    """m0/m1：窗级池化 -> 隐向量 -> （可选 FiLM）-> 解码整窗
       m2  ：逐 patch 隐状态 -> 逐 patch FiLM -> 逐 patch 解码"""

    def __init__(self, ns, dm, win, lat, cond_dim, drop, per_token, use_film, T=1):
        super().__init__()
        enc = ns * dm
        self.to_mu = nn.Linear(enc, lat); self.to_logvar = nn.Linear(enc, lat)
        self.film = nn.Linear(cond_dim, lat * 2) if use_film else None
        self.from_latent = nn.Linear(lat, enc)
        self.recon = nn.Linear(dm, win)
        self.recon_ps = nn.Linear(dm, 1)              # 占位，per_token 时替换
        self.ns, self.dm, self.win, self.lat = ns, dm, win, lat
        self.per_token = per_token; self.drop = nn.Dropout(drop)
        if per_token:
            # W 未必被 token 数整除（如 W=600, T=38），每 token 解码 wpt 点后重采样回 W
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
        # per-token
        T = h.shape[1] - 2
        hs = h[:, :-2, :].reshape(B, self.ns, T, self.dm).permute(0, 2, 1, 3).reshape(B, T, self.ns * self.dm)
        mu = self.to_mu(self.drop(hs))
        z = mu
        if self.film is not None:
            g, b = self.film(cond_seq).chunk(2, dim=-1)
            z = z * (1 + g) + b
        hd = self.from_latent(z)                                   # (B,T,ns*dm)
        hd = hd.reshape(B, T, self.ns, self.dm).permute(0, 2, 1, 3)  # (B,ns,T,dm)
        xh = self.recon_ps(hd).reshape(B, self.ns, T * self.wpt)    # (B,ns,T*wpt)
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
pipe.model.train()

# token 数探测
with torch.no_grad():
    probe = torch.zeros(1 * N_CH, W, device="cuda")
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(1 * N_CH, dtype=torch.long, device="cuda"))[0].last_hidden_state
T_TOK = int(h0.shape[1]) - 2
D_M = int(h0.shape[-1])
log(f"  encode 输出 token 数 T={T_TOK}，d_model={D_M}")

USE_FILM = args.arm != "m0"
PER_TOKEN = args.arm == "m2"
head = Head(N_CH, D_M, W, args.latent, 3, args.drop, PER_TOKEN, USE_FILM, T=T_TOK).cuda()
params = list(head.parameters()) + [p for p in pipe.model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr)
log(f"=== arm={args.arm}  use_film={USE_FILM}  per_token={PER_TOKEN}  ep={args.ep} ===")


def batch_tensors(idx):
    ctx = np.stack([((X[starts[i] - W + 1:starts[i] + 1] - mx) / sx).T for i in idx])   # (B,ns,W)
    cnd = np.stack([((cond_of(starts[i]) - mc) / sc) for i in idx])
    # per-token 条件序列：把窗内状态构造成 T 段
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


# ===== 训练 =====
t0 = time.time()
for ep in range(args.ep):
    idx = np.random.choice(tr, min(args.per_epoch, len(tr)), replace=False)
    tot = 0.0; nb = 0
    for bi in range(0, len(idx), args.bs):
        ctx, cnd, cs = batch_tensors(idx[bi:bi + args.bs])
        xh, tg = fwd(ctx, cnd, cs)
        loss = ((tg - xh) ** 2).mean() / args.acc
        loss.backward()
        if (bi // args.bs + 1) % args.acc == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)   # 修复 m2 发散：per-token 路径梯度按 T=38 累积
            opt.step(); opt.zero_grad(set_to_none=True)
        tot += float(loss.detach()) * args.acc; nb += 1
    log(f"  Ep {ep+1}: loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)")


# ===== 评估 =====
@torch.no_grad()
def score_windows(idx):
    out = []
    for bi in range(0, len(idx), args.bs):
        ctx, cnd, cs = batch_tensors(idx[bi:bi + args.bs])
        xh, tg = fwd(ctx, cnd, cs)
        out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
    return np.concatenate(out)


pipe.model.eval(); head.eval()
s_va = score_windows(va)
theta = float(np.percentile(s_va[purity[va] >= 0.95], 99))
log(f"  θ(val 纯窗 P99) = {theta:.6f}")

pure_te = te[purity[te] >= 0.95]; mix_te = te[purity[te] < 0.95]
s_p = score_windows(pure_te) if len(pure_te) else np.array([np.nan])
s_m = score_windows(mix_te) if len(mix_te) else np.array([np.nan])

res = {"arm": args.arm, "seed": args.seed, "theta": theta, "W": W,
       "n_pure_test": int(len(pure_te)), "n_mixed_test": int(len(mix_te)),
       "fpr_pure": float((s_p > theta).mean()), "fpr_mixed": float((s_m > theta).mean()),
       "score_mean_pure": float(np.nanmean(s_p)), "score_mean_mixed": float(np.nanmean(s_m)),
       "score_p99_pure": float(np.nanpercentile(s_p, 99)), "score_p99_mixed": float(np.nanpercentile(s_m, 99)),
       "train_time_s": time.time() - t0}

# 注入：对纯测试窗逐个通道加 3σ shift
inj = {}
pool = pure_te if len(pure_te) else te
sub = pool[:: max(1, len(pool) // 200)][:200]
# 近常数通道（sd 过小或无变化）注入无意义 -> 排除，避免拉低均值
usable = [c for c in range(N_CH) if sx[c] > 1e-3 and len(np.unique(X[::97, c])) >= 3]
res["inject_channels"] = [CH[c] for c in usable]
for c in usable:
    spans = [(starts[i] - W + 1, starts[i] + 1) for i in sub]
    for a0, b0 in spans:                       # 只改这段，避免整表拷贝
        X[a0:b0, c] += 3.0 * sx[c]
    s = score_windows(sub)
    for a0, b0 in spans:
        X[a0:b0, c] -= 3.0 * sx[c]
    inj[CH[c]] = float((s > theta).mean())
res["inject_shift3sigma_det"] = inj
res["inject_mean"] = float(np.mean(list(inj.values()))) if inj else float("nan")

log(f"  FPR pure={res['fpr_pure']:.4f}  mixed={res['fpr_mixed']:.4f}  "
    f"score mean pure={res['score_mean_pure']:.5f} mixed={res['score_mean_mixed']:.5f}")
log("  注入 3σ 检出率: " + "  ".join(f"{k}={v:.2f}" for k, v in inj.items()) + f"  mean={res['inject_mean']:.3f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.save({"head": head.state_dict(), "enc": pipe.model.state_dict(),
            "norm": {"mx": mx, "sx": sx, "mc": mc, "sc": sc},
            "meta": {"W": W, "n_sensors": N_CH, "arm": args.arm, "per_token": PER_TOKEN,
                     "use_film": USE_FILM, "T": T_TOK, "channels": CH}},
           OUT.replace(".json", "_ck.pt"))
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
log(f"[done] -> {OUT}")
