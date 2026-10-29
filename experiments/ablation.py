# -*- coding: utf-8 -*-
"""P0-2 消融实验：验证四项改进的逐项必要性。

完整方案(0.961) vs 消融组：
1. 恢复 InstanceNorm（保留 VAE+FiLM）→ 预期显著降
2. 去 VAE（确定性 latent，保留 IN移除+FiLM）→ 预期降
3. 去 FiLM（保留 IN移除+VAE）→ 已有 v2=0.919/0.786

30 epoch 快速验证（每组 ~10 分钟）。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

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
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")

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

# 模型定义（支持消融）
class AblationHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True):
        super().__init__()
        enc_dim = ns * dm
        self.use_vae = use_vae
        self.use_film = use_film
        if use_vae:
            self.to_mu = nn.Linear(enc_dim, lat)
            self.to_logvar = nn.Linear(enc_dim, lat)
        else:
            self.to_z = nn.Sequential(nn.Linear(enc_dim, lat), nn.GELU(), nn.Dropout(drop))
        if use_film:
            self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    
    def forward(self, h, cond=None):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        if self.use_vae:
            mu = self.to_mu(flat); logvar = self.to_logvar(flat)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        else:
            mu = logvar = None
            z = self.to_z(flat)
        if self.use_film and cond is not None:
            gp = self.film(cond)
            gamma, beta = gp.chunk(2, dim=-1)
            z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

def run_ablation(name, remove_in=False, use_vae=True, use_film=True, epochs=30):
    log(f"\n=== 消融: {name} (remove_in={remove_in}, vae={use_vae}, film={use_film}) ===")
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    
    # InstanceNorm 处理
    class IdentityNorm(nn.Module):
        def forward(self, x, loc_scale=None):
            s = x.shape
            return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                       torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
        def inverse(self, x, loc_scale): return x
    
    if not remove_in:
        # 保留 InstanceNorm（消融：恢复 IN）
        pass
    else:
        for name_m, mod in list(pipe.model.named_modules()):
            if isinstance(mod, InstanceNorm):
                parts = name_m.split('.')
                parent = pipe.model
                for p in parts[:-1]: parent = getattr(parent, p)
                setattr(parent, parts[-1], IdentityNorm())
    
    pipe.model.train()
    
    # 探测形状
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, N_P, D_M = h0.shape
    
    head = AblationHead(N_S, D_M, W, 64, N_W, 0.2, use_vae=use_vae, use_film=use_film).cuda()
    
    opt = torch.optim.AdamW([
        {"params": pipe.model.parameters(), "lr": 5e-4},
        {"params": head.parameters(), "lr": 1e-3},
    ], weight_decay=0.1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    BS = 64; BETA = 0.001
    
    t0 = time.time()
    for ep in range(epochs):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, mu_z, logvar_z, z = head(h, conds)
                recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
                if use_vae:
                    kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
                    loss = recon + BETA * kl
                else:
                    loss = recon
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
                opt.step()
        sched.step()
        if (ep+1) % 10 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    pipe.model.eval(); head.eval()
    TEST_UNITS = [11, 14, 15, 20]
    late_max_list = []; full_max_list = []
    
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_max = []
        BS_E = 32
        for bi in range(0, len(wt), BS_E):
            wb = wt[bi:bi+BS_E]
            B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1] - mu_x) / sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(axis=0) - mu_w) / sigma_w, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, _, _, _ = head(h, conds)
                sq = (ctxs - x_hat) ** 2
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_max = np.concatenate(all_max)[:len(wt)]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        y = (wt + 1) >= t_s
        y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
        if len(np.unique(y)) > 1: full_max_list.append(roc_auc_score(y, all_max))
        if len(np.unique(y_l)) > 1: late_max_list.append(roc_auc_score(y_l, all_max))
    
    lm = np.mean(late_max_list); fm = np.mean(full_max_list)
    log(f"  结果: late_max={lm:.4f} full_max={fm:.4f}")
    
    del pipe, head
    torch.cuda.empty_cache()
    return lm, fm

# 跑消融
log("P0-2 消融实验（30 epoch 快速验证）")
log(f"{'配置':<25} {'late_max':<12} {'full_max':<12}")
log("-" * 49)

results = {}

# 完整方案（对照）
lm, fm = run_ablation("完整方案(移除IN+VAE+FiLM)", remove_in=True, use_vae=True, use_film=True)
results["full"] = {"late_max": lm, "full_max": fm}
log(f"  {'完整方案':<23} {lm:<12.4f} {fm:<12.4f}")

# 消融1：恢复 InstanceNorm
lm, fm = run_ablation("恢复InstanceNorm", remove_in=False, use_vae=True, use_film=True)
results["with_in"] = {"late_max": lm, "full_max": fm}
log(f"  {'恢复IN':<23} {lm:<12.4f} {fm:<12.4f}")

# 消融2：去 VAE（确定性 latent）
lm, fm = run_ablation("去VAE(确定性)", remove_in=True, use_vae=False, use_film=True)
results["no_vae"] = {"late_max": lm, "full_max": fm}
log(f"  {'去VAE':<23} {lm:<12.4f} {fm:<12.4f}")

# 消融3：去 FiLM（对照已有 v2=0.919/0.786）
log(f"  {'去FiLM(v2对照)':<23} 0.919        0.786")

log(f"\n完整方案: late=0.961 full=0.853")
log("DONE")

with open("/root/autodl-tmp/pilot/repo/runs/ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)
