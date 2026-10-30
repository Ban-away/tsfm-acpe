# -*- coding: utf-8 -*-
"""最小验证：从头训练 CNN-AE，验证重构式在 DS02 渐变退化上是否本质可行。

这是 SA-CVAE 方案的地基验证。如果简单 AE 都做不到 AUC>0.65，
SA-CVAE 加 VAE/注意力/条件也救不了（复杂模型更易过拟合）。

设计：
  - 无 VAE、无自注意力、无条件（最小变量）
  - 从头训练（无预训练权重，无 InstanceNorm 盲区）
  - 多种误差聚合（全窗/后半/逐通道max/逐通道均值）
  - 对比 ν=0.65, v3=0.584, v4=0.476

判定：
  - AUC > 0.70：重构式可行，SA-CVAE 方向成立
  - AUC 0.55-0.70：弱信号，需工况条件（SA-CVAE 的条件可能救）
  - AUC < 0.55：重构式本质不行，换方向
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/ae_probe.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START AE probe")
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
log(f"通道: {N_CH} 传感器 ({tgt_names}) + {len(cov_names)} 工况")

# ============ 收集健康窗 + 计算归一化统计 ============
log("收集训练数据（健康段 cyc<3）")
train_windows = []  # (14, 90)
train_units = [2, 5, 10, 16, 18]
all_train_X = []
for u in train_units:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    all_train_X.append(X)
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_windows.append(X[t-W+1:t+1])  # (90, 14)
log(f"训练窗: {len(train_windows)}")

# 用训练集（健康段）统计归一化 — 关键：不能用全段（会泄露退化信息）
all_train = np.concatenate(all_train_X, axis=0)
mu = all_train.mean(axis=0)  # (14,)
sigma = all_train.std(axis=0) + 1e-6
log(f"归一化: mu range [{mu.min():.2f}, {mu.max():.2f}], sigma range [{sigma.min():.4f}, {sigma.max():.4f}]")

# 转tensor + 归一化 + 转置成 (14, 90)
train_tensors = []
for w in train_windows:
    w_norm = (w - mu) / sigma  # (90, 14)
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))  # (14, 90)
log(f"训练 tensor: {len(train_tensors)}, shape {train_tensors[0].shape}")

# ============ 最简单的 CNN-AE ============
class CNNAE(nn.Module):
    """最简单的 1D 卷积 AE。无 VAE、无注意力、无条件。"""
    def __init__(self, n_ch=14, win=90, latent=32):
        super().__init__()
        # 编码器: (B, 14, 90) → (B, 16, 45) → flatten → (B, 32)
        self.enc = nn.Sequential(
            nn.Conv1d(n_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 16, 3, stride=2, padding=1), nn.ReLU(),  # 90→45
        )
        self.to_latent = nn.Linear(16 * (win//2), latent)
        self.from_latent = nn.Linear(latent, 16 * (win//2))
        # 解码器: (B, 16, 45) → (B, 32, 90) → (B, 14, 90)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(16, 32, 3, stride=2, padding=1, output_padding=1), nn.ReLU(),
            nn.Conv1d(32, n_ch, 3, padding=1),
        )
        self.win_half = win // 2

    def forward(self, x):
        # x: (B, 14, 90)
        h = self.enc(x)  # (B, 16, 45)
        flat = h.flatten(1)  # (B, 16*45)
        z = self.to_latent(flat)  # (B, 32)
        dec_in = self.from_latent(z).reshape(-1, 16, self.win_half)
        x_hat = self.dec(dec_in)  # (B, 14, 90)
        return x_hat, z

model = CNNAE(n_ch=N_CH, win=W, latent=32).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: CNN-AE, {n_params} params, latent=32")

# ============ 训练 ============
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
EPOCHS = 50; BS = 64
log(f"训练: {EPOCHS} epochs, BS={BS}")

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    ep_loss = 0; n = 0
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()  # (B, 14, 90)
        x_hat, z = model(batch)
        loss = nn.functional.mse_loss(x_hat, batch) + 1e-4 * (z**2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ep_loss += loss.item(); n += 1
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"Ep {ep+1}: loss={ep_loss/n:.6f} ({time.time()-t0:.0f}s)")

# ============ 评测（多种误差聚合）============
log("开始评测（多种误差聚合）")
model.eval()
TEST_UNITS = [11, 14, 15, 20]

results = {}
# 4 种误差聚合
auc_full_all = []; auc_late_all = []      # 1. 全窗 MSE
auc_full_max = []; auc_late_max = []      # 2. 逐通道 max MSE（单通道退化敏感）
auc_full_mean = []; auc_late_mean = []    # 3. 逐通道 mean MSE
auc_full_latehalf = []; auc_late_latehalf = []  # 4. 后半窗 MSE

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    # 批量算重构
    all_x = []; all_xhat = []
    BS_E = 64
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        batch = torch.stack([
            torch.tensor(((X[t-W+1:t+1] - mu) / sigma).T, dtype=torch.float32)
            for t in wb
        ]).cuda()  # (B, 14, 90)
        with torch.no_grad():
            x_hat, _ = model(batch)
        all_x.append(batch.cpu().numpy())      # (B, 14, 90)
        all_xhat.append(x_hat.cpu().numpy())   # (B, 14, 90)
    all_x = np.concatenate(all_x, axis=0)[:len(wt)]       # (N, 14, 90)
    all_xhat = np.concatenate(all_xhat, axis=0)[:len(wt)] # (N, 14, 90)
    
    # 逐窗误差（4 种聚合）
    sq = (all_x - all_xhat) ** 2  # (N, 14, 90)
    err_full = sq.mean(axis=(1,2))         # 1. 全窗 MSE: (N,)
    err_max = sq.mean(axis=2).max(axis=1)  # 2. 逐通道 max（先时间均值，再通道max）
    err_mean = sq.mean(axis=2).mean(axis=1)# 3. 逐通道 mean
    err_latehalf = sq[:, :, W//2:].mean(axis=(1,2))  # 4. 后半窗 MSE
    
    # 标签
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    
    def safe_auc(yv, sv):
        return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
    
    r = {
        "full_all": safe_auc(y, err_full),      "late_all": safe_auc(y_l, err_full),
        "full_max": safe_auc(y, err_max),       "late_max": safe_auc(y_l, err_max),
        "full_mean": safe_auc(y, err_mean),     "late_mean": safe_auc(y_l, err_mean),
        "full_latehalf": safe_auc(y, err_latehalf), "late_latehalf": safe_auc(y_l, err_latehalf),
    }
    results[u] = r
    log(f"  u{u}: all={r['late_all']:.4f} max={r['late_max']:.4f} mean={r['late_mean']:.4f} latehalf={r['late_latehalf']:.4f}")
    
    for k in ["late_all", "late_max", "late_mean", "late_latehalf"]:
        v = r[k]
        if not np.isnan(v):
            {"late_all":auc_late_all, "late_max":auc_late_max,
             "late_mean":auc_late_mean, "late_latehalf":auc_late_latehalf}[k].append(v)

log("\n=== 汇总（late AUC，4 种误差聚合）===")
log(f"  全窗 MSE:    {np.mean(auc_late_all):.4f}")
log(f"  逐通道 max:  {np.mean(auc_late_max):.4f}")
log(f"  逐通道 mean: {np.mean(auc_late_mean):.4f}")
log(f"  后半窗 MSE:  {np.mean(auc_late_latehalf):.4f}")
log(f"\n参考: ν=0.65 | v3=0.584 | v4=0.476 | v5=0.489")
best = max(np.mean(auc_late_all), np.mean(auc_late_max), np.mean(auc_late_mean), np.mean(auc_late_latehalf))
log(f"\n最佳: {best:.4f}")
if best > 0.70: log("✅ 重构式可行 → SA-CVAE 方向成立")
elif best > 0.60: log("⚠️ 弱信号 → 需工况条件/VAE 救")
elif best > 0.55: log("⚠️ 极弱 → SA-CVAE 也可能救不了")
else: log("❌ 重构式本质不行 → 换方向（对比学习/密度估计）")

with open("/root/autodl-tmp/pilot/repo/runs/ae_probe_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_all": float(np.mean(auc_late_all)),
                   "late_max": float(np.mean(auc_late_max)),
                   "late_mean": float(np.mean(auc_late_mean)),
                   "late_latehalf": float(np.mean(auc_late_latehalf)),
               },
               "config": {"epochs": EPOCHS, "bs": BS, "latent": 32, "lr": 1e-3}}, f, indent=2)
log("DONE")
