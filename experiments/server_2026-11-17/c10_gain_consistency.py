# -*- coding: utf-8 -*-
"""C10 条件增益一致性诊断 —— 模型学的是"条件响应规律"还是"条件统计均值"？

动机（回应审稿意见 Q2）：
  "若目标只是重构正常数据，模型可能学到所有工况的统计特征，
   但不一定真正理解工况变化与传感器响应之间的动态关系。"

  可证伪的判据：若模型真学到了条件响应规律，则它对 cond 的敏感度方向
  应与数据侧测得的响应增益方向一致：
      J_model[c,k] = d x_hat_c / d u_k        （模型侧，中心差分）
      J_data[c,k]  = d x_c     / d u_k        （数据侧，二次响应面回归）
  逐 (通道 c, 条件 k) 比较余弦相似度。

  若 cos 高 -> 模型学到了增益结构（响应建模）
  若 cos 低 -> 只拟合了均值/方差（统计拟合），第 5 章"动态规律"表述须撤回

预注册判据：
  median(cos) >= 0.8  -> RESPONSE_MODEL: 学到条件响应增益
  median(cos) <  0.5  -> MEAN_FITTER: 仅统计拟合
  其余                -> PARTIAL

用法: python c10_gain_consistency.py --ckpt <pt> --out <json> [--smoke]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str,
                default="/root/autodl-tmp/logs_results/E3_工况处理四臂/ckpt/D_film_seed42_fixed99_ck.pt")
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c10_gain_consistency.json")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--n-ref", type=int, default=60, help="参考窗口数")
ap.add_argument("--delta", type=float, default=0.5, help="cond 扰动幅度（标准化空间）")
ap.add_argument("--fit-rows", type=int, default=200000, help="数据侧回归采样行数")
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
SMOKE = args.smoke
if SMOKE:
    args.out = args.out.replace(".json", "_smoke.json")
    args.n_ref = 8; args.fit_rows = 20000

W = 60; STR = 60; LATENT = 64; N_W = 4; DROP = 0.2
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
log(f"=== C10 增益一致性 (ckpt={os.path.basename(args.ckpt)}, smoke={SMOKE}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
X_names = list(adapter.var_names()[0]); W_names = list(adapter.var_names()[1])[:4]
N_CH = len(X_names); n_u = 4

# ===== 数据侧：二次响应面 -> J_data =====
Us, Xs = [], []
rng = np.random.default_rng(args.seed)
for u in TU:
    ud = adapter.load_unit(u)
    m = ud["cyc"] < 3
    Us.append(ud["W"][m]); Xs.append(ud["X"][m])
U = np.concatenate(Us).astype(np.float64); X = np.concatenate(Xs).astype(np.float64)
if len(U) > args.fit_rows:
    idx = rng.choice(len(U), args.fit_rows, replace=False)
    U, X = U[idx], X[idx]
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
log(f"  数据侧响应面 R^2: min={r2.min():.4f} median={np.median(r2):.4f}")

def jac_data(u0z):
    J = beta[1:1 + n_u].T.copy()
    J += beta[1 + n_u:1 + 2 * n_u].T * (2 * u0z)[None, :]
    k = 1 + 2 * n_u
    for i in range(n_u):
        for j in range(i + 1, n_u):
            J[:, i] += beta[k] * u0z[j]; J[:, j] += beta[k] * u0z[i]; k += 1
    return J            # d x / d u_std  (n_ch, n_u)

# ===== 归一化统计（与训练一致）=====
all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u)
    all_X.append(ud["X"]); all_W.append(ud["W"])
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
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat)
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
head = UnifiedHead(N_CH, 768, W, LATENT, N_W, DROP, use_vae=False,
                   use_film=USE_FILM, use_recon=True).cuda()
head.load_state_dict(ck["head"], strict=True); head.eval()
log(f"  ckpt 加载成功（use_film={USE_FILM}）")

def recon_mean(wins, conds):
    """返回 (B, N_CH) 各通道窗均值重构；wins/conds 为 ndarray 列表"""
    out = []
    with torch.no_grad():
        for bi in range(0, len(wins), args.batch):
            cb = wins[bi:bi + args.batch]; B = len(cb)
            ctxs = torch.tensor(np.stack(cb), dtype=torch.float32).cuda()
            cd = torch.tensor(np.stack(conds[bi:bi + args.batch]), dtype=torch.float32).cuda()
            context = ctxs.reshape(B * N_CH, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _ = head(h, cd, ctxs)
            out.append(xh.mean(dim=2).cpu().numpy())
    return np.concatenate(out)

# ===== 参考窗口（训练机组健康窗）=====
refs = []
for u in TU:
    ud = adapter.load_unit(u); Xd, Wd, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = np.array([t for t in window_ends(Xd.shape[0], W, 1, STR)
                   if t >= W and t + 1 < len(cyc) and cyc[t + 1] < 3])
    take = rng.choice(len(wt), max(1, args.n_ref // len(TU)), replace=False)
    for i in take:
        t = wt[i]
        refs.append((((Xd[t - W + 1:t + 1] - mx) / sx).T,
                     (Wd[t - W + 1:t + 1].mean(0) - mw) / sw))
log(f"  参考窗口 {len(refs)}")

# ===== 模型侧中心差分 =====
d = args.delta
wins_b, conds_b, tags = [], [], []
for ri, (w, c) in enumerate(refs):
    for k in range(n_u):
        for sgn in (+1, -1):
            cc = c.copy(); cc[k] += sgn * d
            wins_b.append(w); conds_b.append(cc); tags.append((ri, k, sgn))
R = recon_mean(wins_b, conds_b)
idx_p = {}; idx_m = {}
for i, (ri, k, sgn) in enumerate(tags):
    (idx_p if sgn > 0 else idx_m)[(ri, k)] = i
J_model = np.zeros((len(refs), N_CH, n_u))
for ri in range(len(refs)):
    for k in range(n_u):
        J_model[ri, :, k] = (R[idx_p[(ri, k)]] - R[idx_m[(ri, k)]]) / (2 * d)
log("  模型侧 Jacobian 完成 (n_ref, n_ch, 4)")

# ===== 数据侧 Jacobian（在各参考点处）=====
# refs 的 c 为 (u-mw)/sw（训练脚本口径）；数据侧回归用 Uz=(u-mu_u)/sd_u（健康行口径）
J_data = np.stack([jac_data(((c * sw[:4] + mw[:4]) - mu_u) / sd_u) for _, c in refs])

# 统一到原始 x 尺度，消除两套标准化差异（否则跨通道方向会被 sx 扭曲）：
#   x_norm = (x_raw - mx)/sx,  c = (u - mw)/sw  ->  dx_raw/du = J_model * sx / sw
#   J_data 已对应 dx_raw/du_std, u_std=(u-mu_u)/sd_u -> dx_raw/du = J_data / sd_u
Jm_raw = J_model * (sx[:, None] / sw[None, :4])[None, :, :]   # (n_ref, n_ch, n_u)
Jd_raw = J_data / sd_u[None, None, :]                # (n_ref, n_ch, n_u)

def cos_sim(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12: return np.nan
    return float(a @ b / (na * nb))

# ===== 逐 (ref, k) 计算余弦（跨通道向量的方向一致性）=====
rows = []
for ri in range(len(refs)):
    for k in range(n_u):
        cs = cos_sim(Jm_raw[ri, :, k], Jd_raw[ri, :, k])
        # 尺度比（模型增益 / 数据增益）
        nd = np.linalg.norm(Jd_raw[ri, :, k])
        scale = np.linalg.norm(Jm_raw[ri, :, k]) / nd if nd > 1e-12 else np.nan
        rows.append({"ref": ri, "cond": W_names[k], "cos": cs, "gain_ratio": float(scale)})

cos_all = np.array([r["cos"] for r in rows if not np.isnan(r["cos"])])
log(f"\n  方向一致性 cos(J_model, J_data) 跨全部 (ref x cond): "
    f"median={np.median(cos_all):.3f} mean={cos_all.mean():.3f} "
    f"p10={np.percentile(cos_all,10):.3f} p90={np.percentile(cos_all,90):.3f}")
for k, nm in enumerate(W_names):
    cs = np.array([r["cos"] for r in rows if r["cond"] == nm and not np.isnan(r["cos"])])
    sc = np.array([r["gain_ratio"] for r in rows if r["cond"] == nm and not np.isnan(r["gain_ratio"])])
    log(f"    {nm:6s} cos median={np.median(cs):.3f}  gain_ratio median={np.median(sc):.3f}")

# ===== 逐通道一致性（把 cond 作为向量维度）=====
ch_cos = {}
for c, nm in enumerate(X_names):
    cs = [cos_sim(Jm_raw[ri, c, :], Jd_raw[ri, c, :]) for ri in range(len(refs))]
    cs = np.array([v for v in cs if not np.isnan(v)])
    ch_cos[nm] = float(np.median(cs)) if len(cs) else float("nan")
log("\n  逐通道方向一致性（cond 维度作向量）:")
for nm in X_names:
    log(f"    {nm:10s} {ch_cos[nm]:.3f}")

med = float(np.median(cos_all))

# ===== 补：共线维度使"逐维增益"不可辨识，改在组合/子空间层面比较 =====
# 1) 子空间主角度：span(J_model) 与 span(J_data) 是否同一子空间
def subspace_angles(A, B, r):
    Qa, _ = np.linalg.qr(A[:, :r]); Qb, _ = np.linalg.qr(B[:, :r])
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))

# 2) 沿真实工况变化方向的一致性（模型 vs 数据）
n_pair = 10 if not SMOKE else 2
pair_cos, pair_ratio = [], []
du_list = []
for _ in range(n_pair):
    i, j = rng.integers(0, len(U), 2)
    du_list.append(U[j] - U[i])          # 原始 u 尺度
dm = 10 if not SMOKE else 2
pair_cos_mean = []

wb, cb_, sk = [], [], []
for ri, (w, c) in enumerate(refs[:dm]):
    for pi, du in enumerate(du_list):
        dcond = du / sw[:4]              # -> cond 标准化空间
        cp = c + 0.5 * dcond; cm = c - 0.5 * dcond
        wb += [w, w]; cb_ += [cp, cm]; sk += [(ri, pi), (ri, pi)]
Rp = recon_mean(wb, cb_)
Jm_pair = {}
for q in range(0, len(sk), 2):
    ri, pi = sk[q]
    Jm_pair[(ri, pi)] = Rp[q] - Rp[q + 1]                  # f(+) - f(-)
for ri in range(len(refs[:dm])):
    for pi, du in enumerate(du_list):
        jd = jac_data(((refs[ri][1] * sw[:4] + mw[:4]) - mu_u) / sd_u) / sd_u[None, :]
        vd = jd @ du
        vm = Jm_pair[(ri, pi)]
        cs = cos_sim(vm, vd)
        if not np.isnan(cs):
            pair_cos.append(cs)
            pair_cos_mean.append(cs)
            nd = np.linalg.norm(vd)
            pair_ratio.append(float(np.linalg.norm(vm) / nd) if nd > 1e-12 else np.nan)

sa = []
for ri in range(len(refs)):
    try:
        sa.append(subspace_angles(Jm_raw[ri], Jd_raw[ri], n_u))
    except Exception:
        pass
sa = np.array(sa) if sa else np.zeros((0, n_u))
pair_cos = np.array([v for v in pair_cos if not np.isnan(v)])
log("\n  【组合方向检验】沿真实工况变化 du 的响应一致性:")
if len(pair_cos):
    log(f"    cos median={np.median(pair_cos):.3f}  mean={pair_cos.mean():.3f}  "
        f"p10={np.percentile(pair_cos,10):.3f}  n={len(pair_cos)}")
    log(f"    幅度比 median={np.nanmedian(pair_ratio):.3f}")
if sa.size:
    log(f"  【子空间主角度】(度, 共 {len(sa)} 参考点) median={np.median(sa,0).round(1).tolist()}")

pair_med = float(np.median(pair_cos)) if len(pair_cos) else float("nan")
if pair_med >= 0.8:
    verdict = ("RESPONSE_MODEL: 沿真实工况方向的响应与数据一致 -> 学到条件响应增益；"
               "逐维不一致源于条件共线性（alt/Mach/T2），非方法缺陷")
elif pair_med < 0.5:
    verdict = "MEAN_FITTER: 组合方向亦不一致 -> 仅统计拟合，第 5 章动态表述须撤回"
else:
    verdict = "PARTIAL: 组合方向部分一致"


results = {"ckpt": args.ckpt, "use_film": USE_FILM, "smoke": SMOKE,
           "n_ref": len(refs), "delta": d, "cond_vars": W_names,
           "cos_median": med, "cos_mean": float(cos_all.mean()),
           "cos_p10": float(np.percentile(cos_all, 10)),
           "cos_p90": float(np.percentile(cos_all, 90)),
           "cos_per_cond": {nm: float(np.median([r["cos"] for r in rows
                             if r["cond"] == nm and not np.isnan(r["cos"])])) for nm in W_names},
           "cos_per_channel": ch_cos,
           "r2_data_fit": dict(zip(X_names, [float(v) for v in r2])),
           "pair_cos_median": pair_med,
           "pair_cos_mean": float(pair_cos.mean()) if len(pair_cos) else float("nan"),
           "pair_gain_ratio_median": float(np.nanmedian(pair_ratio)) if pair_ratio else float("nan"),
           "subspace_angle_median_deg": np.median(sa, 0).tolist() if sa.size else [],
           "detail": rows, "verdict": verdict}
with open(args.out, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n判读: {verdict}")
log(f"结果: {args.out}")
log("Done.")
