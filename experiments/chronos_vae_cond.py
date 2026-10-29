# -*- coding: utf-8 -*-
"""Chronos-VAE + 工况 FiLM：攻 full AUC 瓶颈。

v2 瓶颈：full_max=0.786（早期检测弱 = 工况切换误报）
改进：工况 FiLM 调制 latent（不同工况不同重构基准）

之前 iTrans-Cond（工况 token）无效，但：
- 那是确定性 iTrans（非 VAE）
- 工况作为 token 分散 attention
- VAE+FiLM 在 latent 层调制，不影响 attention + KL 正则防过拟合
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/chronos_vae_cond.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START Chronos-VAE + 工况 FiLM")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

log("加载依赖")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

log("加载 Chronos-2")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# 移除 InstanceNorm
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

for name, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
log("InstanceNorm 已移除")
pipe.model.train()

# 数据 + 双归一化（传感器 + 工况）
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, cov_names = adapter.var_names()
N_CH = len(tgt_names); N_W = len(cov_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
log(f"通道: {N_CH} 传感器 + {N_W} 工况 ({cov_names})")

log("收集训练数据（含工况）")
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

# 双归一化
all_X = np.concatenate(all_train_X, axis=0)
mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
all_W = np.concatenate(all_train_W, axis=0)
mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6

# 探测形状
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S, N_P, D_M = h0.shape
log(f"hidden: ({N_S}, {N_P}, {D_M})")

# 准备训练 tensor
train_tensors = []
for x_w, w_w in train_data:
    xn = (x_w - mu_x) / sigma_x
    wn = (w_w - mu_w) / sigma_w
    train_tensors.append((torch.tensor(xn.T, dtype=torch.float32),
                          torch.tensor(wn, dtype=torch.float32)))
log(f"训练: {len(train_tensors)} 窗")

# VAE + FiLM 重构头
LATENT = 64; DROP = 0.2; BETA = 0.001

class ChronosVAECondHead(nn.Module):
    """VAE + 工况 FiLM：latent 被工况调制。"""
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        # FiLM: 工况 → γ, β (latent 维度)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.win = win; self.lat = lat
        self.drop = nn.Dropout(drop)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)
    
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat)
        logvar = self.to_logvar(flat)
        z = self.reparameterize(mu, logvar)
        # FiLM 工况调制
        film_params = self.film(cond)
        gamma, beta = film_params.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        # Decode
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        x_hat = self.recon(h_dec)
        return x_hat, mu, logvar, z

vae_head = ChronosVAECondHead(N_S, D_M, W, LATENT, N_W, DROP).cuda()
n_vae = sum(p.numel() for p in vae_head.parameters())
log(f"VAE+FiLM: {n_vae} params, latent={LATENT}, cond_dim={N_W}, β={BETA}")

# 训练
opt = torch.optim.AdamW([
    {"params": pipe.model.parameters(), "lr": 5e-4},
    {"params": vae_head.parameters(), "lr": 1e-3},
], weight_decay=0.1)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
EPOCHS = 50; BS = 64
log(f"训练: {EPOCHS} epochs, BS={BS}, lr_enc=5e-4, β={BETA}")

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    ep_recon = 0; ep_kl = 0; n = 0
    pipe.model.train(); vae_head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, mu_z, logvar_z, z = vae_head(h, conds)
            recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
            loss = recon + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_recon += recon.item(); ep_kl += kl.item(); n += 1
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"Ep {ep+1}: recon={ep_recon/n:.4f} kl={ep_kl/n:.4f} ({time.time()-t0:.0f}s)")

# 评测
log("开始评测")
pipe.model.eval(); vae_head.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}
late_recon_list = []; late_max_list = []; full_recon_list = []; full_max_list = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    all_recon = []; all_max = []
    BS_E = 32
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1] - mu_x) / sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(axis=0) - mu_w) / sigma_w, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, _, _, _ = vae_head(h, conds)
            sq = (ctxs - x_hat) ** 2
            all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
            all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    all_recon = np.concatenate(all_recon)[:len(wt)]
    all_max = np.concatenate(all_max)[:len(wt)]
    
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    
    def safe_auc(yv, sv):
        return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
    
    r = {
        "full_recon": safe_auc(y, all_recon), "late_recon": safe_auc(y_l, all_recon),
        "full_max": safe_auc(y, all_max), "late_max": safe_auc(y_l, all_max),
    }
    results[u] = r
    log(f"  u{u}: full={r['full_recon']:.4f}/{r['full_max']:.4f} late={r['late_recon']:.4f}/{r['late_max']:.4f}")
    
    for k, lst in [("late_recon",late_recon_list),("late_max",late_max_list),
                   ("full_recon",full_recon_list),("full_max",full_max_list)]:
        v = r[k]
        if not np.isnan(v): lst.append(v)

log("\n=== 汇总（vs v2 无工况）===")
log(f"  late recon: {np.mean(late_recon_list):.4f}  (v2: 0.890)")
log(f"  late max:   {np.mean(late_max_list):.4f}  (v2: 0.919)")
log(f"  full recon: {np.mean(full_recon_list):.4f}  (v2: 0.747)")
log(f"  full max:   {np.mean(full_max_list):.4f}  (v2: 0.786)")
best_full = np.mean(full_max_list)
log(f"\nfull_max: {best_full:.4f}")
if best_full > 0.80: log("✅✅ 工况 FiLM 突破 full 0.80！")
elif best_full > 0.786: log("✅ 工况 FiLM 提升 full")
elif best_full > 0.78: log("⚠️ 微弱提升")
else: log("⚠️ 无提升/下降")

with open("/root/autodl-tmp/pilot/repo/runs/chronos_vae_cond_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_recon": float(np.mean(late_recon_list)),
                   "late_max": float(np.mean(late_max_list)),
                   "full_recon": float(np.mean(full_recon_list)),
                   "full_max": float(np.mean(full_max_list)),
               },
               "config": {"latent": LATENT, "beta": BETA, "lr_enc": 5e-4, "cond_dim": N_W}}, f, indent=2)
log("DONE")
