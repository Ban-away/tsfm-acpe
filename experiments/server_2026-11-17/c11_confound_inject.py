# -*- coding: utf-8 -*-
"""C11 混淆注入实验 —— 可辨识性边界的实操检验（零训练）。

问题（回应审稿意见 Q3）：
  C7 的单通道注入只改 X、不改 cond，模型必然无法"用工况解释掉"它，
  因此 3sigma 下 14/14 通道 100% 检出是设计使然，不能证明可辨识性没问题。
  真正的问题是：**当故障偏移伴随一个"恰好能解释它"的工况变化时，会不会漏检？**

设计：
  对每个通道 c、强度 amp、混淆系数 alpha in {0, 0.25, 0.5, 1.0}：
    deltax_raw = amp * sx[c] * e_c                    （归一化空间 amp sigma -> 原始尺度）
    deltau_std = pinv(J0) @ deltax_raw                （能最解释该偏移的工况变化）
    cond'      = ((u_std + alpha*deltau_std)*sd_u + mu_u - mw) / sw
    x'         = x + amp（归一化空间，通道 c）
  用 cond' 推理，测检出率。

  alpha=0   -> 无混淆（等价 C7 的 per-channel）
  alpha=1   -> 完全混淆（工况变化精确吸收了 span(J) 内的那部分偏移）
  按理论：残余偏移 = I_c * amp，若 I_c*amp < MDI 则应漏检。

预注册判据：
  对 alpha=1：检出率衰减 delta_det = det(alpha=0) - det(alpha=1)
    I_c < 0.5 的通道 delta_det > 0.3 -> 可辨识性边界在实操中成立
    I_c >= 0.8 的通道 delta_det < 0.1 -> 边界不作用于强可辨识通道
  整体：若所有通道所有 alpha 下检出率仍 ~1 -> 说明该数据无噪声，
       可辨识性边界在当前噪声水平下不构成实际限制（需在真实噪声数据上重做）

用法: python c11_confound_inject.py --ckpt <pt> --out <json> [--smoke]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str,
                default="/root/autodl-tmp/logs_results/E3_工况处理四臂/ckpt/D_film_seed42_fixed99_ck.pt")
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c11_confound.json")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--per-unit", type=int, default=60)
ap.add_argument("--amps", type=str, default="0.2,0.5")
ap.add_argument("--alphas", type=str, default="0,0.25,0.5,1.0")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--fit-rows", type=int, default=200000)
args = ap.parse_args()
SMOKE = args.smoke
if SMOKE:
    args.out = args.out.replace(".json", "_smoke.json")
    args.per_unit = 6; args.amps = "0.5"; args.alphas = "0,1.0"

AMPS = [float(x) for x in args.amps.split(",")]
ALPHAS = [float(x) for x in args.alphas.split(",")]

W = 60; STR = 60; LATENT = 64; N_W = 4; DROP = 0.2; PCT = 99.0
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
ALT_E = [19059.0, 26057.0]; MACH_E = [0.592640995979309, 0.6697530150413511]
log(f"=== C11 混淆注入 (smoke={SMOKE}, amps={AMPS}, alphas={ALPHAS}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
X_names = list(adapter.var_names()[0]); W_names = list(adapter.var_names()[1])[:4]
N_CH = len(X_names); n_u = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# ===== 训练健康行 -> 二次响应面 -> J0（中位工况）=====
rng = np.random.default_rng(args.seed)
Us, Xs = [], []
for u in TU:
    ud = adapter.load_unit(u); m = ud["cyc"] < 3
    Us.append(ud["W"][m]); Xs.append(ud["X"][m])
U = np.concatenate(Us).astype(np.float64); X = np.concatenate(Xs).astype(np.float64)
if len(U) > args.fit_rows:
    i = rng.choice(len(U), args.fit_rows, replace=False); U, X = U[i], X[i]
mu_u = U.mean(0); sd_u = U.std(0) + 1e-12
Uz = (U - mu_u) / sd_u

def build_feat(Uz):
    cols = [np.ones((Uz.shape[0], 1)), Uz]
    for i in range(n_u): cols.append((Uz[:, i] ** 2)[:, None])
    for i in range(n_u):
        for j in range(i + 1, n_u):
            cols.append((Uz[:, i] * Uz[:, j])[:, None])
    return np.hstack(cols)

F = build_feat(Uz)
beta, *_ = np.linalg.lstsq(F, X, rcond=None)
pred = F @ beta
r2 = 1 - ((X - pred) ** 2).sum(0) / ((X - X.mean(0)) ** 2).sum(0)
log(f"  响应面 R^2: min={r2.min():.4f} median={np.median(r2):.4f}")

def jac_at(u0z):
    J = beta[1:1 + n_u].T.copy()
    J += beta[1 + n_u:1 + 2 * n_u].T * (2 * u0z)[None, :]
    k = 1 + 2 * n_u
    for i in range(n_u):
        for j in range(i + 1, n_u):
            J[:, i] += beta[k] * u0z[j]; J[:, j] += beta[k] * u0z[i]; k += 1
    return J

J0 = jac_at(np.zeros(n_u))                  # dx_raw / d u_std
Uu, S, Vt = np.linalg.svd(J0, full_matrices=False)
r = int((S > S[0] * 1e-8).sum())
P = Uu[:, :r] @ Uu[:, :r].T
I_c = np.sqrt(np.clip(1 - np.diag(P), 0, 1))   # 通道可辨识度
Jpinv = np.linalg.pinv(J0)
log(f"  J0 rank={r}  I_c: " + " ".join(f"{X_names[i]}={I_c[i]:.2f}" for i in range(N_CH)))

# ===== 归一化与 ckpt =====
all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u); all_X.append(ud["X"]); all_W.append(ud["W"])
mx = np.concatenate(all_X).mean(0); sx = np.concatenate(all_X).std(0) + 1e-6
mw = np.concatenate(all_W).mean(0); sw = np.concatenate(all_W).std(0) + 1e-6

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
assert np.allclose(ck["norm"]["mx"], mx, atol=1e-3) and np.allclose(ck["norm"]["sx"], sx, rtol=1e-3)
meta = ck["meta"]; assert meta["W"] == W and meta["n_sensors"] == N_CH

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae, use_film, use_recon):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon
    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        mu = self.to_mu(pooled.reshape(B, -1))
        z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), ctxs

log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval(); pipe.model.load_state_dict(ck["enc"], strict=True)
USE_FILM = bool(meta.get("use_film", True))
head = UnifiedHead(N_CH, 768, W, LATENT, N_W, DROP, False, USE_FILM, True).cuda()
head.load_state_dict(ck["head"], strict=True); head.eval()
log(f"  ckpt 加载成功（use_film={USE_FILM}）")

def scores_for(wins, conds):
    out = []
    with torch.no_grad():
        for bi in range(0, len(wins), args.batch):
            cb = wins[bi:bi + args.batch]; B = len(cb)
            ctxs = torch.tensor(np.stack(cb), dtype=torch.float32).cuda()
            cd = torch.tensor(np.stack(conds[bi:bi + args.batch]), dtype=torch.float32).cuda()
            context = ctxs.reshape(B * N_CH, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, tg = head(h, cd, ctxs)
            out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
    return np.concatenate(out)

# ===== theta =====
val_wins, val_conds = [], []
for u in TU:
    ud = adapter.load_unit(u); Xd, Wd, cyc = ud["X"], ud["W"], ud["cyc"]
    cnt = 0
    for t in window_ends(Xd.shape[0], W, 1, STR):
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            val_wins.append(((Xd[t - W + 1:t + 1] - mx) / sx).T)
            val_conds.append((Wd[t - W + 1:t + 1].mean(0) - mw) / sw)
            cnt += 1
    if SMOKE and cnt >= 24: break
theta = float(np.percentile(scores_for(val_wins, val_conds), PCT))
log(f"  theta(val P99) = {theta:.6f}")

# ===== 测试机组 pure 层健康窗 =====
def binkey(row):
    return (int(np.digitize([row[0]], ALT_E)[0]), int(np.digitize([row[1]], MACH_E)[0]))

pool = []
for u in ([11] if SMOKE else TEST):
    ud = adapter.load_unit(u); Xd, Wd, cyc = ud["X"], ud["W"], ud["cyc"]
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    wt = np.array([t for t in window_ends(Xd.shape[0], W, 1, STR) if t >= W])
    hw = wt[(wt + 1) < t_s]
    pure = [t for t in hw if len({binkey(r) for r in Wd[t - W + 1:t + 1]}) == 1]
    take = rng.permutation(len(pure))[:args.per_unit]
    for i in take:
        t = pure[i]
        pool.append((((Xd[t - W + 1:t + 1] - mx) / sx).T,
                     (Wd[t - W + 1:t + 1].mean(0) - mw) / sw))
log(f"  pure 健康窗 {len(pool)}")

wins0 = [w for w, _ in pool]; conds0 = [c for _, c in pool]
s_clean = scores_for(wins0, conds0)
base_fpr = float((s_clean > theta).mean())
log(f"  clean FPR = {base_fpr:.4f}")

results = {"theta": theta, "ckpt": args.ckpt, "amps": AMPS, "alphas": ALPHAS,
           "I_c": dict(zip(X_names, [float(v) for v in I_c])),
           "rank_J0": r, "n_win": len(pool), "clean_fpr": base_fpr,
           "r2_fit_min": float(r2.min()), "grid": {}}

for amp in AMPS:
    for alpha in ALPHAS:
        det = {}
        for c in range(N_CH):
            # 归一化空间注入 amp -> 原始尺度偏移
            dx_raw = np.zeros(N_CH); dx_raw[c] = amp * sx[c]
            du_std = Jpinv @ dx_raw                          # (n_u,)
            new_conds = []
            for _, cond in pool:
                u_std = (((cond * sw[:4] + mw[:4]) - mu_u) / sd_u) + alpha * du_std
                u_raw = u_std * sd_u + mu_u
                new_conds.append((u_raw - mw[:4]) / sw[:4])
            inj = [w.copy() for w in wins0]
            for w in inj: w[c, :] += amp
            s = scores_for(inj, new_conds)
            det[str(c)] = float((s > theta).mean())
        results["grid"][f"amp{amp:g}_a{alpha:g}"] = det
        log(f"  amp={amp:g} alpha={alpha:g}: " +
            " ".join(f"{X_names[c]}={det[str(c)]:.2f}" for c in range(N_CH)))

# ===== 判据 =====
diag = {}
weak = [i for i in range(N_CH) if I_c[i] < 0.5]
strong = [i for i in range(N_CH) if I_c[i] >= 0.8]
for amp in AMPS:
    d0 = results["grid"][f"amp{amp:g}_a0"]
    d1 = results["grid"][f"amp{amp:g}_a1"]
    dd = {str(c): d0[str(c)] - d1[str(c)] for c in range(N_CH)}
    kk = f"amp{amp:g}"
    diag[kk] = {
        "delta_weak_mean": float(np.mean([dd[str(c)] for c in weak])) if weak else None,
        "delta_strong_mean": float(np.mean([dd[str(c)] for c in strong])) if strong else None,
        "weak_channels": [X_names[c] for c in weak],
        "strong_channels": [X_names[c] for c in strong],
        "delta_per_channel": dd,
    }
    log("\n  amp=%g 混淆衰减 dDet(alpha 0->1): 弱可辨识通道均值=%s, 强可辨识通道均值=%s"
        % (amp, diag[kk]["delta_weak_mean"], diag[kk]["delta_strong_mean"]))
results["confound_delta"] = diag

min_det = min(min(v.values()) for v in results["grid"].values())
if min_det > 0.95:
    verdict = ("NO_EFFECT: 所有通道/强度/混淆系数下检出率均>0.95 -> "
               "该数据噪声水平过低，可辨识性边界不构成实操限制（须在真实噪声数据上重做）")
else:
    dw = [v["delta_weak_mean"] for v in diag.values() if v["delta_weak_mean"] is not None]
    ds = [v["delta_strong_mean"] for v in diag.values() if v["delta_strong_mean"] is not None]
    if dw and ds and np.mean(dw) > 0.3 and np.mean(ds) < 0.1:
        verdict = "BOUNDARY_CONFIRMED: 弱可辨识通道在完全混淆下显著漏检，强可辨识通道不受影响"
    else:
        mw_ = float(np.mean(dw)) if dw else float("nan")
        ms_ = float(np.mean(ds)) if ds else float("nan")
        verdict = f"PARTIAL: 弱通道衰减={mw_:.3f}, 强通道衰减={ms_:.3f}"
results["verdict"] = verdict
log(f"\n判读: {verdict}")

with open(args.out, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"结果: {args.out}")
log("Done.")
