# -*- coding: utf-8 -*-
"""C12 条件短路消融 —— 自重构 vs 预测式 vs 逐时刻条件化（回应审稿 Q2 的正面实验）。

背景（C10 实测）：
  当前 D 臂 = 自重构（完整窗编码→重构完整窗）+ 窗级 FiLM。
  模型对 cond 的响应幅度仅为数据侧的 1.3% —— 条件被 x 的自重构"短路"。
  且窗级一组 γ/β 无时间分辨率，表达不了"工况驱动的逐时刻动态响应"。

三模式（其余全部与 D 臂 fixed99 对齐）：
  self    : target=输入窗自身（= D 臂现状，对照）
  next    : target=右移一位（预测式，切断自复制路径）——复用 UnifiedHead use_recon=False
  next_ps : next + 逐时刻 FiLM（γ/β 由窗内逐时刻工况序列生成，逐时刻调制隐状态）

预注册判据（C12 的主要输出是"条件化强度"，不是刷分）：
  1. 增益比 gain_ratio（沿真实 Δu 的模型响应幅度 / 数据侧响应幅度）：
       self 参考 = 0.013（C10）
       next/next_ps >= 0.30  -> 条件短路被切断（条件通路承担了实质响应）
  2. 方向一致性 cos（组合方向）：
       self 参考 = 0.665；>= 0.8 -> 方向精确
  3. 检测性能 composite_5（max + val P99 固定口径）：
       不低于 D 臂 0.8823 - 0.05（允许弱化换解释性）

用法:
  python c12_shortcut_break.py --mode next --seed 42 [--ep 300] [--smoke]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", type=str, required=True, choices=["self", "next", "next_ps"])
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ep", type=int, default=300)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--primary_pct", type=float, default=99.0)
args = ap.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
OUT_DIR = "/root/autodl-tmp/logs_results/C12_条件短路消融"
os.makedirs(OUT_DIR, exist_ok=True)

W = 60; STR = 60; LATENT = 64; BETA = 0.001; WD = 0.001
LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0; LOSS_TYPE = "mae"; DROP = 0.2
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
BS = args.bs; ACC = 1; EBS = BS * ACC; EP = 2 if args.smoke else args.ep
if args.smoke:
    TU = [2, 5]; TEST = [11]

MODE = args.mode
USE_PS = (MODE == "next_ps")
log(f"=== C12 mode={MODE} (seed={args.seed}, EP={EP}, smoke={args.smoke}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# ===== 全局归一化统计（train-only，与 D 臂一致）=====
all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u); all_X.append(ud["X"]); all_W.append(ud["W"])
mx = np.concatenate(all_X).mean(0); sx = np.concatenate(all_X).std(0) + 1e-6
mw = np.concatenate(all_W).mean(0); sw = np.concatenate(all_W).std(0) + 1e-6

# ===== 窗口构造：cond 用逐时刻序列（W,4），窗均值在用时取 =====
def build_windows():
    train_w, val_w = [], []
    for u in TU:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        uw = []
        for t in wt:
            if t + 1 < len(cyc) and cyc[t + 1] < 3:
                uw.append((((X[t - W + 1:t + 1] - mx) / sx).T,
                           (Wm[t - W + 1:t + 1] - mw) / sw))
        n_val = max(1, int(len(uw) * 0.2))
        val_w.extend(uw[:n_val]); train_w.extend(uw[n_val:])
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"X": X, "Wm": Wm, "wt": wt, "y": (wt + 1) >= t_s,
                        "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    return train_w, val_w, test_data

t0d = time.time()
train_w, val_w, test_data = build_windows()
log(f"训练窗:{len(train_w)} 验证窗:{len(val_w)} ({time.time()-t0d:.0f}s)")
if args.smoke:
    train_w = train_w[:400]; val_w = val_w[:80]

train_t = [(torch.tensor(x, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
           for x, c in train_w]
val_t = [(torch.tensor(x, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
         for x, c in val_w]

# ===== 模型 =====
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

class UnifiedHead(nn.Module):
    """self/next 模式：窗级 FiLM（与 D 臂一致）"""
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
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
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv) if self.use_vae else mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        if self.use_recon:
            target = ctxs
        else:
            target = torch.zeros_like(ctxs)
            target[:, :, :-1] = ctxs[:, :, 1:]
            target[:, :, -1] = ctxs[:, :, -1]
        return xh, target, mu, lv

class UnifiedHeadPS(nn.Module):
    """next_ps 模式：逐 token 隐状态 + 逐 token FiLM（工况序列按段聚合）
    Chronos-2 encode 输出 (B*ns, T+2, dm)，T 为 patch token 数（60 点 -> T=4），
    每个 token 覆盖 wpt=W/T 个 timestep；decoder 每 token 生成 wpt 个点。"""
    def __init__(self, ns, dm, win, lat, cond_dim, drop, T=4):
        super().__init__()
        enc_dim = ns * dm
        assert win % T == 0, f"win {win} 不能被 token 数 {T} 整除"
        self.T = T; self.wpt = win // T
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon_ps = nn.Linear(enc_dim, ns * self.wpt)
        self.ns = ns; self.dm = dm; self.win = win; self.lat = lat
    def forward(self, h, cond_seq, ctxs):
        # h: (B*ns, T+2, dm)
        B = h.shape[0] // self.ns
        T = h.shape[1] - 2
        hs = h[:, :-2, :].reshape(B, self.ns, T, self.dm)
        hs = hs.permute(0, 2, 1, 3).reshape(B, T, self.ns * self.dm)
        mu = self.to_mu(hs); lv = self.to_logvar(hs)            # (B, T, lat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        # 工况序列 (B, W, 4) -> 按 token 分段均值 (B, T, 4)
        cs = cond_seq.reshape(B, T, self.wpt, -1).mean(dim=2)
        gb = self.film(cs)                                       # (B, T, 2*lat)
        g, b = gb.chunk(2, dim=-1)
        z = z * (1 + g) + b                                      # 逐 token 调制
        h_dec = self.from_latent(z)                              # (B, T, ns*dm)
        seg = self.recon_ps(h_dec)                               # (B, T, ns*wpt)
        xh = seg.reshape(B, T, self.ns, self.wpt).permute(0, 2, 1, 3).reshape(B, self.ns, self.win)
        target = torch.zeros_like(ctxs)
        target[:, :, :-1] = ctxs[:, :, 1:]
        target[:, :, -1] = ctxs[:, :, -1]
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=2)     # (B, T)
        return xh, target, mu, (kl, )

log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W] - mx) / sx).T, dtype=torch.float32).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=torch.zeros(N_CH, dtype=torch.long).cuda())[0].last_hidden_state
N_S, _, D_M = h0.shape
log(f"  encode OK: N_S={N_S}, D_M={D_M}")

if USE_PS:
    T_TOKENS = int(h0.shape[1]) - 2
    log(f"  patch token 数 T={T_TOKENS} (每 token 覆盖 {W // T_TOKENS} 个 timestep)")
    head = UnifiedHeadPS(N_S, D_M, W, LATENT, N_W, DROP, T=T_TOKENS).cuda()
else:
    head = UnifiedHead(N_S, D_M, W, LATENT, N_W, DROP, use_vae=True, use_film=True,
                       use_recon=(MODE == "self")).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

def cond_of(cs):
    """cs: (B, W, 4) 逐时刻工况张量 -> head 输入"""
    return cs if USE_PS else cs.mean(dim=1)

# ===== 训练 =====
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), EBS):
        idx = perm[bi:bi + EBS]
        opt.zero_grad()
        for mi in range(0, len(idx), BS):
            midx = idx[mi:mi + BS]; B = len(midx)
            ctxs = torch.stack([train_t[i][0] for i in midx]).cuda()
            conds = torch.stack([train_t[i][1] for i in midx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, target, mu, aux = head(h, cond_of(conds), ctxs)
                if LOSS_TYPE == "mae":
                    r = nn.functional.l1_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
                else:
                    r = nn.functional.mse_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
                if USE_PS:
                    klv = aux[0].mean()
                else:
                    klv = -0.5 * (1 + aux - mu ** 2 - aux.exp()).sum(dim=1).mean()
                loss = r + BETA * klv
                if torch.isnan(loss) or torch.isinf(loss):
                    opt.zero_grad(); break
                loss.backward()
        torch.nn.utils.clip_grad_norm_(list(pipe.model.parameters()) + list(head.parameters()), GRAD_CLIP)
        opt.step()
    sch.step()
    torch.cuda.empty_cache()
    if (ep + 1) % 50 == 0 or (args.smoke and (ep + 1) % 1 == 0):
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# ===== 评测（fixed99：max 分数 + val P99）=====
pipe.model.eval(); head.eval()
def sq_batch(tensors_list):
    out = []
    with torch.no_grad():
        for bi in range(0, len(tensors_list), 32):
            idx = list(range(bi, min(bi + 32, len(tensors_list)))); B = len(idx)
            ctxs = torch.stack([tensors_list[i][0] for i in idx]).cuda()
            conds = torch.stack([tensors_list[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target, _, _ = head(h, cond_of(conds), ctxs)
            out.append(((target - xh) ** 2).cpu().numpy())
    return np.concatenate(out)

val_sq = np.nan_to_num(sq_batch(val_t), nan=0.0, posinf=1e10, neginf=0.0)
test_sq = {}; all_y, all_yl = [], []
for u in TEST:
    td = test_data[u]; wt = td["wt"]
    wins = [((td["X"][t - W + 1:t + 1] - mx) / sx).T for t in wt]
    cseq = [(td["Wm"][t - W + 1:t + 1] - mw) / sw for t in wt]
    tl = [(torch.tensor(a, dtype=torch.float32), torch.tensor(c, dtype=torch.float32))
          for a, c in zip(wins, cseq)]
    test_sq[u] = np.nan_to_num(sq_batch(tl), nan=0.0, posinf=1e10, neginf=0.0)
    all_y.extend(td["y"]); all_yl.extend(td["yl"])
all_y = np.asarray(all_y, bool); all_yl = np.asarray(all_yl, bool)

def max_score(sq): return sq.mean(axis=2).max(axis=1)
val_max = max_score(val_sq)
thr = float(np.percentile(val_max, args.primary_pct))
test_max = np.concatenate([max_score(test_sq[u]) for u in TEST])
pred = test_max > thr
TP = int((pred & all_y).sum()); FP = int((pred & ~all_y).sum())
FN = int((~pred & all_y).sum()); TN = int((~pred & ~all_y).sum())
f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
prec = TP / (TP + FP) if TP + FP else 0.0
rec = TP / (TP + FN) if TP + FN else 0.0
fpr = FP / (FP + TN) if FP + TN else 0.0
acc = (TP + TN) / len(all_y)
auc_f = float(roc_auc_score(all_y, test_max)); auc_l = float(roc_auc_score(all_yl, test_max))
comp5 = (auc_l + auc_f + f1 + acc + (1 - fpr)) / 5
metrics = {"f1": f1, "prec": prec, "rec": rec, "fpr": fpr, "acc": acc,
           "auc_full": auc_f, "auc_late": auc_l, "composite_5": comp5, "threshold": thr}
log(f"  fixed99: F1={f1:.4f} AUC={auc_f:.4f} AUC_late={auc_l:.4f} FPR={fpr:.4f} composite5={comp5:.4f}")

# ===== 内置增益一致性检验（与 C10 同口径，但全在归一化空间）=====
log("增益一致性检验...")
# 数据侧：训练窗 timestep 级 (x_norm, u_norm) 二次回归
Xn_all = np.concatenate([x.T for x, _ in train_w[:4000]])  # x:(N_CH,W) -> 每窗 (W,N_CH) 拼为 (n,N_CH)
Un_all = np.concatenate([c for _, c in train_w[:4000]])                             # (n, 4)
def build_feat(U):
    cols = [np.ones((U.shape[0], 1)), U]
    for i in range(N_W): cols.append((U[:, i] ** 2)[:, None])
    for i in range(N_W):
        for j in range(i + 1, N_W):
            cols.append((U[:, i] * U[:, j])[:, None])
    return np.hstack(cols)
F = build_feat(Un_all)
beta_d, *_ = np.linalg.lstsq(F, Xn_all, rcond=None)
def jac_data(u0):
    J = beta_d[1:1 + N_W].T.copy()
    J += beta_d[1 + N_W:1 + 2 * N_W].T * (2 * u0)[None, :]
    k = 1 + 2 * N_W
    for i in range(N_W):
        for j in range(i + 1, N_W):
            J[:, i] += beta_d[k] * u0[j]; J[:, j] += beta_d[k] * u0[i]; k += 1
    return J

# 模型侧：中心差分（同 C10）
def recon_mean_norm(win_list, cond_mean_list):
    out = []
    with torch.no_grad():
        for bi in range(0, len(win_list), 32):
            B = len(win_list[bi:bi + 32])
            ctxs = torch.tensor(np.stack(win_list[bi:bi + 32]), dtype=torch.float32).cuda()
            if USE_PS:
                # 对整窗施加同一 cond 偏移（等价于 cond_mean 偏移）
                cs = np.stack(cond_mean_list[bi:bi + 32])[:, None, :]  # (B,1,4) 广播
                cd = torch.tensor(np.broadcast_to(cs, (B, W, N_W)).copy(), dtype=torch.float32).cuda()
            else:
                cd = torch.tensor(np.stack(cond_mean_list[bi:bi + 32]), dtype=torch.float32).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _, _ = head(h, cd, ctxs)
            out.append(xh.mean(dim=2).cpu().numpy())
    return np.concatenate(out)

rng = np.random.default_rng(args.seed)
refs = [train_w[i] for i in rng.choice(len(train_w), min(30, len(train_w)), replace=False)]
d = 0.5
wb, cb, tags = [], [], []
for ri, (x, c) in enumerate(refs):
    cm = c.mean(0)
    for k in range(N_W):
        for sgn in (1, -1):
            wb.append(x); cb.append(cm.copy()); cb[-1][k] += sgn * d; tags.append((ri, k, sgn))
R = recon_mean_norm(wb, cb)
ip = {}; im = {}
for i, (ri, k, sgn) in enumerate(tags):
    (ip if sgn > 0 else im)[(ri, k)] = i
Jm = np.zeros((len(refs), N_CH, N_W))
for ri in range(len(refs)):
    for k in range(N_W):
        Jm[ri, :, k] = (R[ip[(ri, k)]] - R[im[(ri, k)]]) / (2 * d)
Jd = np.stack([jac_data(c.mean(0)) for _, c in refs])    # (n_ref, N_CH, N_W) 归一化空间

def cosv(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 1e-12 and nb > 1e-12 else np.nan

# 组合方向：真实 Δu（相邻 timestep 差）
pair_cos, pair_ratio = [], []
for ri in range(len(refs)):
    c = refs[ri][1]
    for _ in range(3):
        i, j = rng.integers(0, len(Un_all), 2)
        du = Un_all[j] - Un_all[i]
        if np.linalg.norm(du) < 1e-6: continue
        vd = Jd[ri] @ du
        vm = Jm[ri] @ du
        cs = cosv(vm, vd)
        if not np.isnan(cs):
            pair_cos.append(cs)
            nd = np.linalg.norm(vd)
            pair_ratio.append(np.linalg.norm(vm) / nd if nd > 1e-12 else np.nan)
pair_cos = np.array(pair_cos); pair_ratio = np.array(pair_ratio)
gain_ratio = float(np.median(pair_ratio)) if len(pair_ratio) else float("nan")
cos_dir = float(np.median(pair_cos)) if len(pair_cos) else float("nan")
cos_per_cond = {}
for k, nm in enumerate(["alt", "Mach", "TRA", "T2"]):
    v = [cosv(Jm[ri, :, k], Jd[ri, :, k]) for ri in range(len(refs))]
    v = [x for x in v if not np.isnan(x)]
    cos_per_cond[nm] = float(np.median(v)) if v else float("nan")
log(f"  gain_ratio(组合方向, median) = {gain_ratio:.4f}   [self 参考 0.013, 判据 >=0.30]")
log(f"  cos_dir(组合方向) = {cos_dir:.4f}           [self 参考 0.665]")
log(f"  cos_per_cond = {cos_per_cond}")

verdict = ("SHORTCUT_BROKEN: 条件通路承担实质响应（gain_ratio>=0.30）" if gain_ratio >= 0.30
           else "STILL_SHORTED: 条件化仍弱（gain_ratio<0.30）")
log(f"判读: {verdict}")

# ===== 保存 =====
res = {"mode": MODE, "seed": args.seed, "ep": EP, "smoke": args.smoke,
       "metrics": metrics, "gain_ratio": gain_ratio, "cos_dir": cos_dir,
       "cos_per_cond": cos_per_cond, "verdict": verdict,
       "ref_gain_self": 0.013, "ref_cos_self": 0.665,
       "ref_composite5_D_arm": 0.8823}
tag = "_smoke" if args.smoke else ""
out_json = os.path.join(OUT_DIR, f"c12_{MODE}_s{args.seed}{tag}.json")
with open(out_json, "w") as f:
    json.dump(res, f, indent=2, default=str)
log(f"结果: {out_json}")

if not args.smoke:
    ck = {"head": head.state_dict(),
          "enc": {k: v for k, v in pipe.model.state_dict().items()},
          "norm": {"mx": mx, "sx": sx, "mw": mw, "sw": sw},
          "meta": {"W": W, "n_sensors": N_CH, "mode": MODE, "use_film": True,
                   "latent": LATENT, "ep": EP},
          "args": vars(args)}
    ck_path = os.path.join(OUT_DIR, f"c12_{MODE}_s{args.seed}_ck.pt")
    torch.save(ck, ck_path)
    log(f"ckpt: {ck_path}")
log("Done.")
