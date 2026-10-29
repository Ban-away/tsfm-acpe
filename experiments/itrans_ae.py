# -*- coding: utf-8 -*-
"""实验 C：iTransformer-AE（变量当 token），验证 transformer 架构是否适合燃机异常检测。

与 CNN-AE（0.865）公平对比：
- 同数据划分、同归一化、同训练轮数、同评测
- 唯一区别：模型架构（iTransformer vs CNN）

iTransformer 设计：
- 变量当 token（14 个传感器 = 14 个 token）
- transformer attention 在变量间 → 天生通道耦合
- bottleneck 强制压缩
- 重构头

判定：
- > 0.865：transformer 有优势 → 加预训练+条件有空间
- ≈ 0.865：架构非关键 → 改进重点在预训练/条件
- < 0.865：CNN 更适合 → 放弃 transformer 路线
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/itrans.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START iTransformer-AE")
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

# ============ 数据 + 归一化（跟 CNN-AE 一样）============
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
mu = all_train.mean(axis=0)
sigma = all_train.std(axis=0) + 1e-6
log(f"归一化: mu [{mu.min():.2f},{mu.max():.2f}]")

train_tensors = []
for w in train_windows:
    w_norm = (w - mu) / sigma
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))  # (14, 90)
log(f"训练: {len(train_tensors)} 窗")

# ============ iTransformer-AE ============
class iTransformerAE(nn.Module):
    """iTransformer 式 AE：变量当 token，attention 在变量间。
    
    改进点（相对原始 iTransformer）：
    1. 加 bottleneck（强制压缩，异常检测需要）
    2. 加重构头（原始是预测头）
    3. 通道耦合（原始 iTransformer 已有，PatchTST 没有）
    """
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch
        # 变量当 token: Linear(win, d_model)
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        
        # Bottleneck
        self.to_latent = nn.Sequential(
            nn.Linear(n_ch * d_model, latent), nn.GELU(), nn.Dropout(drop))
        self.from_latent = nn.Linear(latent, n_ch * d_model)
        
        # Recon
        self.recon = nn.Linear(d_model, win)
        self.d_model = d_model
    
    def forward(self, x):
        # x: (B, 14, 90)
        B = x.shape[0]
        # 变量当 token: (B, 14, 90) → (B, 14, d_model)
        h = self.var_embed(x) + self.pos_embed
        # Transformer attention 在 14 个变量间
        h = self.encoder(h)  # (B, 14, d_model)
        # Bottleneck
        h_flat = h.reshape(B, -1)  # (B, 14*d_model)
        z = self.to_latent(h_flat)  # (B, latent)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)  # (B, 14, d_model)
        # Recon
        x_hat = self.recon(h_dec)  # (B, 14, 90)
        return x_hat, z

model = iTransformerAE(n_ch=N_CH, win=W, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: iTransformer-AE, {n_params} params, d_model=128, 3 layers, latent=32")

# ============ 训练（跟 CNN-AE 一样）============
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
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        x_hat, z = model(batch)
        loss = nn.functional.mse_loss(x_hat, batch) + 1e-4 * (z**2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ep_loss += loss.item(); n += 1
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"Ep {ep+1}: loss={ep_loss/n:.6f} ({time.time()-t0:.0f}s)")

# ============ 评测（跟 CNN-AE 一样的 4 种误差聚合）============
log("开始评测")
model.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}
auc_late_all = []; auc_late_max = []; auc_late_mean = []; auc_late_latehalf = []
auc_full_all = []; auc_full_max = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    all_x = []; all_xhat = []
    BS_E = 64
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        batch = torch.stack([
            torch.tensor(((X[t-W+1:t+1] - mu) / sigma).T, dtype=torch.float32)
            for t in wb
        ]).cuda()
        with torch.no_grad():
            x_hat, _ = model(batch)
        all_x.append(batch.cpu().numpy())
        all_xhat.append(x_hat.cpu().numpy())
    all_x = np.concatenate(all_x, axis=0)[:len(wt)]
    all_xhat = np.concatenate(all_xhat, axis=0)[:len(wt)]
    
    sq = (all_x - all_xhat) ** 2
    err_full = sq.mean(axis=(1,2))
    err_max = sq.mean(axis=2).max(axis=1)
    err_mean = sq.mean(axis=2).mean(axis=1)
    err_latehalf = sq[:, :, W//2:].mean(axis=(1,2))
    
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    
    def safe_auc(yv, sv):
        return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
    
    r = {
        "full_all": safe_auc(y, err_full), "late_all": safe_auc(y_l, err_full),
        "full_max": safe_auc(y, err_max), "late_max": safe_auc(y_l, err_max),
        "late_mean": safe_auc(y_l, err_mean), "late_latehalf": safe_auc(y_l, err_latehalf),
    }
    results[u] = r
    log(f"  u{u}: full={r['full_all']:.4f} late={r['late_all']:.4f} max={r['late_max']:.4f}")
    
    for k, lst in [("late_all",auc_late_all),("late_max",auc_late_max),
                   ("late_mean",auc_late_mean),("late_latehalf",auc_late_latehalf),
                   ("full_all",auc_full_all),("full_max",auc_full_max)]:
        v = r[k]
        if not np.isnan(v): lst.append(v)

log("\n=== 汇总（vs CNN-AE vs Chronos-2改进）===")
log(f"  late 全窗:      {np.mean(auc_late_all):.4f}  (CNN-AE: 0.851, Chronos2: 0.699)")
log(f"  late 逐通道max: {np.mean(auc_late_max):.4f}  (CNN-AE: 0.865, Chronos2: 0.780)")
log(f"  late 逐通道mean:{np.mean(auc_late_mean):.4f}  (CNN-AE: 0.851, Chronos2: 0.699)")
log(f"  late 后半窗:    {np.mean(auc_late_latehalf):.4f}  (CNN-AE: 0.852, Chronos2: 0.704)")
log(f"  full 全窗:      {np.mean(auc_full_all):.4f}  (CNN-AE: 0.706, Chronos2: 0.614)")
log(f"  full 逐通道max: {np.mean(auc_full_max):.4f}  (CNN-AE: 0.712, Chronos2: 0.667)")
log(f"\n参考: ν=0.65 | v3=0.584 | CNN-AE=0.865")
best = max(np.mean(auc_late_all), np.mean(auc_late_max))
log(f"\n最佳 late: {best:.4f}")
if best > 0.865: log("✅ iTransformer 超越 CNN-AE → 架构有优势，加预训练+条件有空间")
elif best > 0.80: log("⚠️ 接近 CNN-AE → 架构可用，改进重点在预训练/条件")
elif best > 0.70: log("⚠️ 低于 CNN-AE → 需调优或换架构")
else: log("❌ 远低于 CNN-AE → 放弃 transformer 路线")

with open("/root/autodl-tmp/pilot/repo/runs/itrans_ae_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_all": float(np.mean(auc_late_all)),
                   "late_max": float(np.mean(auc_late_max)),
                   "late_mean": float(np.mean(auc_late_mean)),
                   "late_latehalf": float(np.mean(auc_late_latehalf)),
                   "full_all": float(np.mean(auc_full_all)),
                   "full_max": float(np.mean(auc_full_max)),
               },
               "config": {"epochs": EPOCHS, "bs": BS, "d_model": 128, "layers": 3,
                          "latent": 32, "lr": 1e-3}}, f, indent=2)
log("DONE")
