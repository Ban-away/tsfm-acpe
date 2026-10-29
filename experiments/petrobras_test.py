# -*- coding: utf-8 -*-
"""Petrobras 跨域验证：真实工业燃机数据（79测点，normal/abnormal）。

验证 VAE 改进方案在真实工业数据上的跨域泛化性。
- normal 段训练，test-0/test-1 段评测
- AUC（normal vs test 可区分性）+ Mann-Whitney 检验
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
import pandas as pd
from scipy.stats import mannwhitneyu
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/petrobras.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True

W = 90; STRIDE = 60; EPOCHS = 30; BS = 64; LATENT = 64; BETA = 0.001
RESULTS_DIR = "/root/autodl-tmp/pilot/repo/runs/full_validation"

log("=== Petrobras 跨域验证 ===")

CSV_PATH = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"
df = pd.read_csv(CSV_PATH)
META = ["role", "offset_seconds"]
sensors = [c for c in df.columns if c not in META]
roles = list(dict.fromkeys(df["role"].tolist()))
log(f"  传感器: {len(sensors)} 个, 段: {roles}, 总行数: {len(df)}")

# 分段
segments = {}
for r in roles:
    seg = df[df["role"] == r].reset_index(drop=True)
    segments[r] = seg[sensors].to_numpy(np.float32)
    log(f"  {r}: {len(seg)} 行")

# normal 段训练
normal = segments[roles[0]]  # 假设第一个 role 是 normal
mu = normal.mean(axis=0); sigma = normal.std(axis=0) + 1e-6

# 滑窗
from tsfm_acpe.data.windowing import window_ends
train_windows = []
wt = window_ends(normal.shape[0], W, 1, STRIDE)
for t in wt:
    train_windows.append((normal[t-W+1:t+1] - mu) / sigma)
train_tensors = [torch.tensor(w.T, dtype=torch.float32) for w in train_windows]
log(f"  训练窗: {len(train_tensors)}")

N_CH = len(sensors)

class iTransVAE(nn.Module):
    def __init__(self, n_ch, win, d_model=128, nhead=4, num_layers=3, latent=64, drop=0.1):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent); self.to_logvar = nn.Linear(enc_dim, latent)
        self.from_latent = nn.Linear(latent, enc_dim); self.recon = nn.Linear(d_model, win)
    def forward(self, x):
        B = x.shape[0]
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        h_flat = h.reshape(B, -1)
        mu = self.to_mu(h_flat); logvar = self.to_logvar(h_flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h_dec), mu, logvar

set_seed(42)
model = iTransVAE(N_CH, W, 128, 4, 3, LATENT, 0.1).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        x_hat, mu_z, logvar = model(batch)
        recon = nn.functional.mse_loss(x_hat, batch, reduction='none').sum(dim=(1,2)).mean()
        kl = -0.5 * (1 + logvar - mu_z**2 - logvar.exp()).sum(dim=1).mean()
        loss = recon + BETA * kl
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测：各段重构误差
model.eval()
from sklearn.metrics import roc_auc_score

seg_errors = {}
for r in roles:
    seg = segments[r]
    seg_norm = (seg - mu) / sigma
    wt = window_ends(seg.shape[0], W, 1, STRIDE)
    errors = []
    for bi in range(0, len(wt), BS):
        wb = wt[bi:bi+BS]
        batch = torch.stack([torch.tensor(seg_norm[t-W+1:t+1].T, dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            x_hat, _, _ = model(batch)
            sq = (batch - x_hat)**2
            errors.extend(sq.mean(dim=(1,2)).cpu().numpy())
    seg_errors[r] = np.array(errors[:len(wt)])
    log(f"  {r}: {len(wt)} 窗, 误差 mean={np.mean(seg_errors[r]):.6f} std={np.std(seg_errors[r]):.6f}")

# AUC（normal vs 各 test 段）
normal_err = seg_errors[roles[0]]
results = {}
for r in roles[1:]:
    test_err = seg_errors[r]
    # AUC: normal=0, test=1
    y = np.concatenate([np.zeros(len(normal_err)), np.ones(len(test_err))])
    s = np.concatenate([normal_err, test_err])
    auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")
    
    # Mann-Whitney U 检验
    try:
        u_stat, p_val = mannwhitneyu(normal_err, test_err, alternative="less")
    except:
        u_stat, p_val = float("nan"), float("nan")
    
    results[r] = {"auc": float(auc), "mannwhitney_u": float(u_stat), "p_value": float(p_val),
                  "normal_mean": float(normal_err.mean()), "test_mean": float(test_err.mean())}
    sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else "ns"
    log(f"  AUC(normal vs {r}): {auc:.4f}, Mann-Whitney p={p_val:.6f} {sig}")

# 保存
out = {"config": {"model": "iTrans-VAE", "dataset": "Petrobras", "n_sensors": N_CH,
                   "epochs": EPOCHS, "latent": LATENT, "beta": BETA, "roles": roles},
       "results": results}
with open(os.path.join(RESULTS_DIR, "cross_petrobras.json"), "w") as f:
    json.dump(out, f, indent=2)
log("保存: cross_petrobras.json")
log("DONE")
