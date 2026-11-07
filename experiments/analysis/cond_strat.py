# -*- coding: utf-8 -*-
"""工况分层验证：按 alt/Mach/TRA/T2 分档报告 AUC，验证 FiLM 逐工况有效。

训练 Chronos-VAE-FiLM（50ep）→ 逐窗口误差 → 按工况分档算 AUC。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/cond_strat.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3; EPOCHS = 50; BS = 64; LATENT = 64; BETA = 0.001

log("=== 工况分层验证 ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 数据
train_units = [2, 5, 10, 16, 18]
all_train_X = []; all_train_W = []; train_data = []
for u in train_units:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    all_train_X.append(X); all_train_W.append(Wm)
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_data.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))

all_X = np.concatenate(all_train_X, axis=0)
mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
all_W = np.concatenate(all_train_W, axis=0)
mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6

train_tensors = []
for x_w, w_w in train_data:
    xn = (x_w - mu_x) / sigma_x; wn = (w_w - mu_w) / sigma_w
    train_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))

# 模型
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype), torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class VAECondHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); logvar = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        gp = self.film(cond); gamma, beta = gp.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

log("加载 Chronos-2...")
torch.manual_seed(42); np.random.seed(42)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S, _, D_M = h0.shape
head = VAECondHead(N_S, D_M, W, LATENT, N_W, 0.2).cuda()

opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": 5e-4}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.1)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

log(f"训练 {EPOCHS} epochs...")
t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, mu_z, logvar_z, z = head(h, conds)
            recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
            loss = recon + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测：逐窗口误差 + 工况
log("工况分层评测...")
pipe.model.eval(); head.eval()
TEST_UNITS = [11, 14, 15, 20]
cond_names = ["alt", "Mach", "TRA", "T2"]

all_results = {}

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    errors = []; cond_vals = []  # 逐窗口误差 + 工况
    BS_E = 32
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, _, _, _ = head(h, conds)
            sq = (ctxs - x_hat)**2
            errors.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
            cond_vals.extend(Wm[wb-W+1+1].cpu().numpy() if hasattr(Wm, 'cpu') else np.array([Wm[t] for t in wb]))
    
    errors = np.array(errors[:len(wt)])
    cond_vals = np.array([Wm[t] for t in wt])  # 每窗口的工况（取窗口末尾行）
    
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt+1) >= t_s
    y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
    
    def sa(yv, sv): return roc_auc_score(yv, sv) if len(np.unique(yv))>1 else float("nan")
    
    # 全局 AUC
    global_late = sa(y_l, errors)
    global_full = sa(y, errors)
    
    # 工况分层（每个工况变量分 3 档：低/中/高）
    strat = {"global": {"late_max": global_late, "full_max": global_full, "n": len(wt)}}
    
    for ci, cname in enumerate(cond_names):
        cvals = cond_vals[:, ci]
        p33 = np.percentile(cvals, 33)
        p66 = np.percentile(cvals, 66)
        
        for tier, lo, hi in [("low", cvals.min(), p33), ("mid", p33, p66), ("high", p66, cvals.max()+1)]:
            mask = (cvals >= lo) & (cvals < hi)
            if mask.sum() > 10:  # 至少 10 个窗口
                tier_late = sa(y_l[mask], errors[mask]) if len(np.unique(y_l[mask]))>1 else float("nan")
                tier_full = sa(y[mask], errors[mask]) if len(np.unique(y[mask]))>1 else float("nan")
                strat[f"{cname}_{tier}"] = {"late_max": tier_late, "full_max": tier_full, "n": int(mask.sum())}
            else:
                strat[f"{cname}_{tier}"] = {"late_max": None, "full_max": None, "n": int(mask.sum())}
    
    all_results[u] = strat
    log(f"  u{u}: global late={global_late:.4f} full={global_full:.4f}")
    for ci, cname in enumerate(cond_names):
        for tier in ["low", "mid", "high"]:
            k = f"{cname}_{tier}"
            if k in strat:
                s = strat[k]
                late_str = f"{s['late_max']:.4f}" if s['late_max'] is not None else "N/A"
                log(f"    {cname}_{tier}: late={late_str} n={s['n']}")

# 汇总
log("\n=== 工况分层汇总 ===")
log(f"{'工况档':<20} {'u11':<10} {'u14':<10} {'u15':<10} {'u20':<10} {'均值':<10}")
log("-" * 60)

# 全局
vals = [all_results[u]["global"]["late_max"] for u in TEST_UNITS]
log(f"{'global':<20} {vals[0]:<10.4f} {vals[1]:<10.4f} {vals[2]:<10.4f} {vals[3]:<10.4f} {np.mean(vals):<10.4f}")

for cname in cond_names:
    for tier in ["low", "mid", "high"]:
        k = f"{cname}_{tier}"
        vals = []
        for u in TEST_UNITS:
            v = all_results[u].get(k, {}).get("late_max")
            vals.append(v)
        valid = [v for v in vals if v is not None and not np.isnan(v)]
        mean_v = np.mean(valid) if valid else None
        row = f"{k:<20} "
        for v in vals:
            row += f"{v:<10.4f}" if v is not None and not np.isnan(v) else f"{'N/A':<10}"
        row += f"{mean_v:<10.4f}" if mean_v else f"{'N/A':<10}"
        log(row)

# 保存
out = {"config": {"model": "Chronos-VAE-FiLM", "epochs": EPOCHS, "seed": 42}, "results": all_results}
with open("/root/autodl-tmp/code/runs/full_validation/L_condition_stratification.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
log("保存: L_condition_stratification.json")
log("DONE")
