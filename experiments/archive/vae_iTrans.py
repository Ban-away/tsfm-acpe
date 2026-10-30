# -*- coding: utf-8 -*-
"""实验 H：iTransformer + VAE latent 空间异常检测。

基于 iTransformer 时序模型架构，改进为 VAE：
1. encoder → latent μ, σ（分布建模，而非确定性 bottleneck）
2. 异常分数 = 重构损失 + KL 散度（双重信号）
3. β-VAE 控制 KL 权重（防 posterior collapse）

突破 MSE 重构天花板（0.86）的尝试：
- KL 散度捕捉 latent 分布偏离（退化数据偏离健康 latent 分布）
- 双重信号比单纯 MSE 更敏感
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/vae.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START iTransformer-VAE")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
W = 90; STRIDE = 60; N_CYC = 3

log("加载依赖")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, cov_names = adapter.var_names()
N_CH = len(tgt_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
log(f"通道: {N_CH} 传感器")

# 数据 + 归一化
log("收集训练数据")
train_units = [2, 5, 10, 16, 18]
all_train_X = []; train_windows = []
for u in train_units:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    all_train_X.append(X)
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_windows.append(X[t-W+1:t+1])

all_train = np.concatenate(all_train_X, axis=0)
mu = all_train.mean(axis=0); sigma = all_train.std(axis=0) + 1e-6

train_tensors = []
for w in train_windows:
    w_norm = (w - mu) / sigma
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))
log(f"训练: {len(train_tensors)} 窗")

# ============ iTransformer-VAE ============
class iTransVAE(nn.Module):
    """iTransformer + VAE：latent 空间分布建模。
    
    改进（相对原始 iTransformer）：
    1. latent μ, σ 分布建模（vs 确定性 bottleneck）
    2. 重构 + KL 双目标（vs 单纯重构）
    3. 异常分数 = 重构 + KL（双重信号）
    """
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model; self.latent = latent
        
        # iTransformer encoder
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        
        # VAE latent: μ, σ
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent)
        self.to_logvar = nn.Linear(enc_dim, latent)
        
        # Decoder
        self.from_latent = nn.Linear(latent, enc_dim)
        self.recon = nn.Linear(d_model, win)
    
    def encode(self, x):
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        return h.reshape(h.shape[0], -1)  # (B, n_ch*d_model)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        B = z.shape[0]
        h = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h)  # (B, n_ch, win)
    
    def forward(self, x):
        B = x.shape[0]
        h_flat = self.encode(x)
        mu = self.to_mu(h_flat)
        logvar = self.to_logvar(h_flat)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar, z
    
    def loss(self, x, x_hat, mu, logvar, beta=0.01):
        """β-VAE loss: recon + β * KL"""
        recon = nn.functional.mse_loss(x_hat, x, reduction='none').sum(dim=(1,2)).mean()
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1).mean()
        return recon + beta * kl, recon, kl

model = iTransVAE(n_ch=N_CH, win=W, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: iTransVAE, {n_params} params, latent=32, β=0.01")

# ============ 训练 ============
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
EPOCHS = 50; BS = 64; BETA = 0.01
log(f"训练: {EPOCHS} epochs, BS={BS}, β={BETA}")

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    ep_recon = 0; ep_kl = 0; n = 0
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        x_hat, mu_z, logvar_z, z = model(batch)
        loss, recon, kl = model.loss(batch, x_hat, mu_z, logvar_z, beta=BETA)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ep_recon += recon.item(); ep_kl += kl.item(); n += 1
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"Ep {ep+1}: recon={ep_recon/n:.4f} kl={ep_kl/n:.4f} ({time.time()-t0:.0f}s)")

# ============ 评测（多种异常分数）============
log("开始评测（多种异常分数）")
model.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}
late_recon_list = []; late_max_list = []; late_kl_list = []; late_rk_list = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    all_recon = []; all_kl = []; all_max = []
    BS_E = 64
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        batch = torch.stack([
            torch.tensor(((X[t-W+1:t+1] - mu) / sigma).T, dtype=torch.float32)
            for t in wb
        ]).cuda()
        with torch.no_grad():
            x_hat, mu_z, logvar_z, z = model(batch)
            sq = (batch - x_hat) ** 2
            recon_mse = sq.mean(dim=(1,2)).cpu().numpy()
            recon_max = sq.mean(dim=2).max(dim=1).values.cpu().numpy()
            kl = (-0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1)).cpu().numpy()
        all_recon.append(recon_mse); all_max.append(recon_max); all_kl.append(kl)
    
    all_recon = np.concatenate(all_recon)[:len(wt)]
    all_max = np.concatenate(all_max)[:len(wt)]
    all_kl = np.concatenate(all_kl)[:len(wt)]
    
    kl_norm = all_kl / (all_kl.max() + 1e-6)
    recon_norm = all_recon / (all_recon.max() + 1e-6)
    combined = recon_norm + kl_norm
    
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    
    def safe_auc(yv, sv):
        return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
    
    r = {
        "late_recon": safe_auc(y_l, all_recon),
        "late_max": safe_auc(y_l, all_max),
        "late_kl": safe_auc(y_l, all_kl),
        "late_combined": safe_auc(y_l, combined),
    }
    results[u] = r
    log(f"  u{u}: recon={r['late_recon']:.4f} max={r['late_max']:.4f} kl={r['late_kl']:.4f} combined={r['late_combined']:.4f}")
    
    for k, lst in [("late_recon",late_recon_list),("late_max",late_max_list),
                   ("late_kl",late_kl_list),("late_combined",late_rk_list)]:
        v = r[k]
        if not np.isnan(v): lst.append(v)

# 简化汇总
log("\n=== 汇总（vs iTransformer基线）===")
log(f"  recon MSE:     {np.mean(late_recon_list):.4f}  (iTrans: 0.822)")
log(f"  逐通道 max:    {np.mean(late_max_list):.4f}  (iTrans: 0.859, CNN: 0.865)")
log(f"  KL 散度:       {np.mean(late_kl_list):.4f}  (新)")
log(f"  recon+KL:      {np.mean(late_rk_list):.4f}  (新)")
log(f"\n参考: iTrans=0.859 | CNN-AE=0.865 | ν=0.65")
best = max(np.mean(late_max_list), np.mean(late_kl_list), np.mean(late_rk_list))
log(f"\n最佳: {best:.4f}")
if best > 0.88: log("✅ VAE 突破天花板 → latent 空间有效")
elif best > 0.86: log("✅ 超越基线 → VAE 有优势")
elif best > 0.84: log("⚠️ 持平基线 → VAE 无额外价值")
else: log("⚠️ 低于基线 → VAE 过平滑")

with open("/root/autodl-tmp/pilot/repo/runs/vae_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_recon": float(np.mean(late_recon_list)),
                   "late_max": float(np.mean(late_max_list)),
                   "late_kl": float(np.mean(late_kl_list)),
                   "late_combined": float(np.mean(late_rk_list)),
               },
               "config": {"d_model": 128, "layers": 3, "latent": 32, "beta": BETA, "lr": 1e-3}}, f, indent=2)
log("DONE")
