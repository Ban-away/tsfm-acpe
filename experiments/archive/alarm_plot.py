# -*- coding: utf-8 -*-
"""告警示例图：u15 机组重构误差时间线 + 阈值 + 告警区间 + onset。

20ep 快速训练，画图保存 PNG。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3; EPOCHS = 20; BS = 64; LATENT = 64; BETA = 0.001

log("=== 告警示例图 ===")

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
head = VAECondHead(N_S, D_M, W, LATENT, 4, 0.2).cuda()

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
log(f"训练完成 ({time.time()-t0:.0f}s)")

# u15 逐窗口误差
log("计算 u15 逐窗口误差...")
pipe.model.eval(); head.eval()
ud = adapter.load_unit(15)
X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
wt = window_ends(X.shape[0], W, 1, STRIDE)

errors = []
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
errors = np.array(errors[:len(wt)])

# 转换为飞行周期
wt_cyc = np.array([cyc[t] for t in wt])

# 健康段阈值
lab = label_row(labels_df, 15)
t_s_row = int(lab.t_s_row) - ud["first_row"]
t_s_cyc = int(cyc[t_s_row])
healthy_mask = wt_cyc < t_s_cyc
p99 = np.percentile(errors[healthy_mask], 99)
p95 = np.percentile(errors[healthy_mask], 95)

# 告警（k=3连续超P99）
alarm_mask = np.zeros(len(errors), dtype=bool)
consecutive = 0
for i, e in enumerate(errors):
    if e > p99:
        consecutive += 1
        if consecutive >= 3:
            alarm_mask[i] = True
            alarm_mask[i-1] = True
            alarm_mask[i-2] = True
    else:
        consecutive = 0

alarm_first = np.argmax(alarm_mask) if alarm_mask.any() else -1
alarm_cyc = wt_cyc[alarm_first] if alarm_first >= 0 else -1

log(f"u15: t_s={t_s_cyc}周期, P99={p99:.6f}, 首次告警={alarm_cyc}周期, 提前={t_s_cyc-alarm_cyc if alarm_cyc>0 else 'N/A'}周期")

# 画图
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(wt_cyc, errors, 'b-', alpha=0.7, linewidth=0.8, label='Reconstruction Error')
ax.axhline(y=p99, color='r', linestyle='--', linewidth=1.5, label=f'P99 Threshold ({p99:.4f})')
ax.axhline(y=p95, color='orange', linestyle=':', linewidth=1, label=f'P95 ({p95:.4f})')
ax.axvline(x=t_s_cyc, color='green', linestyle='-', linewidth=2, label=f'Degradation Onset (cycle {t_s_cyc})')
if alarm_first >= 0:
    ax.axvline(x=alarm_cyc, color='red', linestyle='-', linewidth=2, alpha=0.5, label=f'First Alarm (cycle {alarm_cyc})')
    alarm_cycs = wt_cyc[alarm_mask]
    ax.scatter(alarm_cycs, errors[alarm_mask], color='red', s=10, zorder=5, label='Alarm Window')

ax.set_xlabel('Flight Cycle', fontsize=12)
ax.set_ylabel('Reconstruction Error (max MSE)', fontsize=12)
ax.set_title(f'Unit 15: Anomaly Detection Timeline (Chronos-VAE-FiLM)\nEarly Warning: {t_s_cyc-alarm_cyc} cycles before onset' if alarm_cyc>0 else f'Unit 15: Anomaly Detection Timeline', fontsize=13)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/root/autodl-tmp/pilot/repo/runs/full_validation/alarm_example_u15.png", dpi=150)
log("图已保存: alarm_example_u15.png")
log("DONE")
