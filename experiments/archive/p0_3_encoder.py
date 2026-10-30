# -*- coding: utf-8 -*-
"""P0-3：冻结 vs 微调 vs 随机初始化编码器，证明大模型驱动有效性。

3 组对比：
1. 冻结编码器（requires_grad=False，只训 VAE+FiLM 头）
2. 微调编码器（当前最优 = 0.961，对照）
3. 随机初始化编码器（重置 Chronos-2 权重）

判定：
- 冻结 << 微调 → 预训练权重经微调有贡献 → 大模型驱动坐实
- 随机初始化 << 微调 → 预训练权重有贡献 → 大模型驱动坐实
- 冻结 ≈ 微调 → 微调不重要，但大模型仍然驱动（冻结也是用大模型）
- 随机初始化 ≈ 微调 → 预训练无贡献 → 大模型驱动存疑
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
N_CH = len(adapter.var_names()[0])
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

class ChronosVAECondHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); logvar = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        gp = self.film(cond)
        gamma, beta = gp.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

def reset_weights(m):
    """随机初始化权重（transformer 标准初始化）。"""
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

def run_mode(name, freeze_encoder=False, random_init=False, epochs=30):
    log(f"\n=== {name} (freeze={freeze_encoder}, random={random_init}) ===")
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    
    # 移除 InstanceNorm
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.')
            parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    
    # 随机初始化
    if random_init:
        pipe.model.apply(reset_weights)
        log("  编码器已随机初始化")
    
    # 冻结
    if freeze_encoder:
        for p in pipe.model.parameters():
            p.requires_grad = False
        log("  编码器已冻结")
    
    pipe.model.train()
    
    # 探测形状
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, N_P, D_M = h0.shape
    
    head = ChronosVAECondHead(N_S, D_M, W, 64, 4, 0.2).cuda()
    
    # 优化器（冻结时只训 head）
    if freeze_encoder:
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.1)
    else:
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
                if not freeze_encoder:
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
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(axis=0) - mu_w) / sigma_w, dtype=torch.float32) for t in wb]).cuda()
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

# 跑对比
log("P0-3: 冻结 vs 微调 vs 随机初始化（30 epoch）")
log(f"{'配置':<25} {'late_max':<12} {'full_max':<12}")
log("-" * 49)

results = {}

# 1. 冻结编码器
lm, fm = run_mode("冻结编码器", freeze_encoder=True, random_init=False)
results["frozen"] = {"late_max": lm, "full_max": fm}
log(f"  {'冻结编码器':<23} {lm:<12.4f} {fm:<12.4f}")

# 2. 微调编码器（对照=0.961）
log(f"  {'微调编码器(对照)':<23} 0.961        0.853")
results["finetuned"] = {"late_max": 0.961, "full_max": 0.853}

# 3. 随机初始化
lm, fm = run_mode("随机初始化编码器", freeze_encoder=False, random_init=True)
results["random"] = {"late_max": lm, "full_max": fm}
log(f"  {'随机初始化':<23} {lm:<12.4f} {fm:<12.4f}")

log(f"\n判定:")
f = results["frozen"]; r = results["random"]
if f["late_max"] < 0.90 and r["late_max"] < 0.90:
    log("✅ 冻结和随机都远低于微调 → 大模型驱动坐实")
elif f["late_max"] < 0.90:
    log("⚠️ 冻结低但随机不低 → 预训练权重不重要，架构重要")
elif r["late_max"] < 0.90:
    log("⚠️ 随机低但冻结不低 → 微调不重要，预训练足够")
else:
    log("⚠️ 两者都高 → 大模型驱动存疑")
log("DONE")

with open("/root/autodl-tmp/pilot/repo/runs/p0_3_results.json", "w") as f:
    json.dump(results, f, indent=2)
