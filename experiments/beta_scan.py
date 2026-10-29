# -*- coding: utf-8 -*-
"""β 扫描：在 iTrans-VAE 上快速找最优 KL 权重。

当前 β=0.01 → late_max=0.923
扫描 β=0.001/0.01/0.05/0.1，找最优，再应用到 Chronos-2。

每个 β 30 epoch（iTrans 快），~25s/配置，总 ~2 分钟。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
W = 90; STRIDE = 60; N_CYC = 3

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")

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

class iTransVAE(nn.Module):
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent)
        self.to_logvar = nn.Linear(enc_dim, latent)
        self.from_latent = nn.Linear(latent, enc_dim)
        self.recon = nn.Linear(d_model, win)
    
    def forward(self, x):
        B = x.shape[0]
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        h_flat = h.reshape(B, -1)
        mu_z = self.to_mu(h_flat)
        logvar = self.to_logvar(h_flat)
        z = mu_z + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h_dec), mu_z, logvar

def run_beta(beta, epochs=30):
    model = iTransVAE().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    BS = 64
    
    for ep in range(epochs):
        perm = np.random.permutation(len(train_tensors))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            batch = torch.stack([train_tensors[i] for i in idx]).cuda()
            x_hat, mu_z, logvar = model(batch)
            recon = nn.functional.mse_loss(x_hat, batch, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar - mu_z**2 - logvar.exp()).sum(dim=1).mean()
            loss = recon + beta * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    
    # 评测
    model.eval()
    TEST_UNITS = [11, 14, 15, 20]
    late_max_list = []; late_recon_list = []
    
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, cyc = ud["X"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []
        BS_E = 64
        for bi in range(0, len(wt), BS_E):
            wb = wt[bi:bi+BS_E]
            batch = torch.stack([torch.tensor(((X[t-W+1:t+1] - mu) / sigma).T, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                x_hat, _, _ = model(batch)
                sq = (batch - x_hat) ** 2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_recon = np.concatenate(all_recon)[:len(wt)]
        all_max = np.concatenate(all_max)[:len(wt)]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
        if len(np.unique(y_l)) > 1:
            late_recon_list.append(roc_auc_score(y_l, all_recon))
            late_max_list.append(roc_auc_score(y_l, all_max))
    
    return np.mean(late_recon_list), np.mean(late_max_list)

log("β 扫描（iTrans-VAE，30 epoch）")
log(f"{'β':<10} {'late_recon':<12} {'late_max':<12}")
log("-" * 34)

results = {}
for beta in [0.001, 0.01, 0.05, 0.1]:
    t0 = time.time()
    recon, mx = run_beta(beta, epochs=30)
    results[beta] = {"late_recon": float(recon), "late_max": float(mx)}
    log(f"  {beta:<10.3f} {recon:<12.4f} {mx:<12.4f} ({time.time()-t0:.0f}s)")

log("\n最优 β:")
best_beta = max(results, key=lambda k: results[k]["late_max"])
log(f"  β={best_beta} → late_max={results[best_beta]['late_max']:.4f}")

with open("/root/autodl-tmp/pilot/repo/runs/beta_scan_results.json", "w") as f:
    json.dump(results, f, indent=2)
log("DONE")
