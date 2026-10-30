# -*- coding: utf-8 -*-
"""MLP-AE 基线：非时序非CNN的通用深度学习，强化"时序模型驱动"对比。

MLP-AE flatten 时间维度，不建模时序依赖，代表"非时序深度学习驱动"。
如果 MLP-AE << 时序模型 → 证明时序建模的必要性。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/mlp_ae.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
W = 90; STRIDE = 60; N_CYC = 3; EPOCHS = 50; BS = 64; LATENT = 64

log("=== MLP-AE 基线（非时序深度学习）===")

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
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))  # (14, 90)
log(f"训练: {len(train_tensors)} 窗")

# MLP-AE：flatten 时间维度，不建模时序依赖
class MLPAE(nn.Module):
    def __init__(self, n_ch=14, win=90, latent=64):
        super().__init__()
        flat_dim = n_ch * win  # 1260
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, 512), nn.ReLU(),
            nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, latent))
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256), nn.ReLU(),
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, flat_dim))
        self.n_ch = n_ch; self.win = win
    def forward(self, x):
        B = x.shape[0]
        flat = x.reshape(B, -1)  # (B, 1260) — flatten 时间维度
        z = self.encoder(flat)
        x_hat = self.decoder(z).reshape(B, self.n_ch, self.win)
        return x_hat, z

torch.manual_seed(42); np.random.seed(42)
model = MLPAE(N_CH, W, LATENT).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: MLP-AE, {n_params} params, flatten 时间维度（非时序）")

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        x_hat, z = model(batch)
        loss = nn.functional.mse_loss(x_hat, batch)
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.6f} ({time.time()-t0:.0f}s)")

# 评测
model.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}; late_max_l = []; full_max_l = []; late_recon_l = []; full_recon_l = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    all_recon = []; all_max = []
    for bi in range(0, len(wt), BS):
        wb = wt[bi:bi+BS]
        batch = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu)/sigma).T, dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            x_hat, _ = model(batch)
            sq = (batch - x_hat)**2
            all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
            all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    all_recon = np.concatenate(all_recon)[:len(wt)]
    all_max = np.concatenate(all_max)[:len(wt)]
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt+1) >= t_s; y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    r = {"full_recon": sa(y,all_recon), "late_recon": sa(y_l,all_recon), "full_max": sa(y,all_max), "late_max": sa(y_l,all_max)}
    results[u] = r
    for k,lst in [("late_max",late_max_l),("late_recon",late_recon_l),("full_max",full_max_l),("full_recon",full_recon_l)]:
        if not np.isnan(r[k]): lst.append(r[k])

summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l), "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
log(f"\nMLP-AE: late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
log(f"对比: 时序模型(Chronos-VAE-FiLM) late=0.958, CNN-AE late=0.882, ν=0.65")

config = {"exp_id": "L_mlp_ae", "seed": 42, "model": "MLP-AE", "note": "flatten时间维度，非时序深度学习", "epochs": EPOCHS, "latent": LATENT, "lr": "1e-3"}
out = {"config": config, "results": {"per_unit": results, "summary": summary}}
with open("/root/autodl-tmp/pilot/repo/runs/full_validation/L_mlp_ae.json", "w") as f:
    json.dump(out, f, indent=2)
log("保存: L_mlp_ae.json")
log("DONE")
