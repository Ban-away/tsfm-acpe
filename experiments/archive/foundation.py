# -*- coding: utf-8 -*-
"""实验 F：自训练时序基础模型（iTransformer + 掩码重构预训练）+ 异常检测改进。

满足两个硬要求：
1. 时序模型基础：iTransformer encoder + 掩码重构自预训练（foundation model 范式）
2. 模型改进：掩码重构预训练 + bottleneck + 重构头 + 变量间 attention

两阶段：
  阶段1：掩码重构预训练（学通用时序表示，保留水平信息）
  阶段2：异常检测微调（bottleneck + 重构头，健康段微调）

对比基线：
  iTransformer（从头训练，无预训练）: late_max=0.859
  CNN-AE: late_max=0.865
  Chronos-2 改进: late_max=0.780
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/foundation.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START 时序基础模型")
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

# ============ 数据 + 归一化 ============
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

# ============ 时序基础模型 ============
class TimeSeriesFoundation(nn.Module):
    """时序基础模型：iTransformer encoder + 掩码重构预训练 + 异常检测头。
    
    架构改进：
    1. 变量当 token（iTransformer 式，通道耦合）
    2. 掩码重构预训练（foundation model 范式，保留水平）
    3. bottleneck 强制压缩（异常检测适配）
    4. 重构头（异常检测目标）
    """
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch
        self.win = win
        self.d_model = d_model
        
        # 共享 encoder
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        
        # 阶段1：掩码重构预训练头
        self.mask_token = nn.Parameter(torch.zeros(win))
        self.pretrain_head = nn.Linear(d_model, win)
        
        # 阶段2：异常检测头（bottleneck + recon）
        self.to_latent = nn.Sequential(
            nn.Linear(n_ch * d_model, latent), nn.GELU(), nn.Dropout(drop))
        self.from_latent = nn.Linear(latent, n_ch * d_model)
        self.det_recon = nn.Linear(d_model, win)
    
    def encode(self, x):
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        return h  # (B, n_ch, d_model)
    
    def pretrain_forward(self, x, mask_ratio=0.3):
        """阶段1：掩码重构预训练。"""
        B = x.shape[0]
        rand = torch.rand(B, self.win, device=x.device)
        mask = rand < mask_ratio  # (B, win)
        mask_expand = mask.unsqueeze(1).expand(-1, self.n_ch, -1)  # (B, n_ch, win)
        mt = self.mask_token.unsqueeze(0).unsqueeze(0).expand(B, self.n_ch, -1)
        x_masked = torch.where(mask_expand, mt, x)
        h = self.encode(x_masked)
        x_hat = self.pretrain_head(h)  # (B, n_ch, win)
        # loss: 只算被 mask 的位置
        diff = (x_hat - x) ** 2 * mask_expand.float()
        loss = diff.sum() / mask_expand.float().sum().clamp(min=1)
        return loss
    
    def detect_forward(self, x):
        """阶段2：异常检测（bottleneck + recon）。"""
        B = x.shape[0]
        h = self.encode(x)  # (B, n_ch, d_model)
        h_flat = h.reshape(B, -1)
        z = self.to_latent(h_flat)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        x_hat = self.det_recon(h_dec)
        return x_hat, z

model = TimeSeriesFoundation(n_ch=N_CH, win=W, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: TimeSeriesFoundation, {n_params} params")

# ============ 阶段1：掩码重构预训练 ============
log("\n=== 阶段1：掩码重构预训练 ===")
opt1 = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=50)
EPOCHS1 = 50; BS = 64
log(f"预训练: {EPOCHS1} epochs, BS={BS}, mask_ratio=0.3")

t0 = time.time()
for ep in range(EPOCHS1):
    perm = np.random.permutation(len(train_tensors))
    ep_loss = 0; n = 0
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        loss = model.pretrain_forward(batch, mask_ratio=0.3)
        opt1.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt1.step()
        ep_loss += loss.item(); n += 1
    sched1.step()
    if (ep+1) % 10 == 0:
        log(f"  Ep {ep+1}: mask_loss={ep_loss/n:.6f} ({time.time()-t0:.0f}s)")

# ============ 阶段2：异常检测微调 ============
log("\n=== 阶段2：异常检测微调 ===")
# 冻结预训练头，只训练异常检测头 + 微调 encoder
opt2 = torch.optim.AdamW([
    {"params": [p for n, p in model.named_parameters() if "pretrain_head" not in n and "mask_token" not in n],
     "lr": 1e-3},
], weight_decay=1e-4)
sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=50)
EPOCHS2 = 50
log(f"微调: {EPOCHS2} epochs, BS={BS}")

t0 = time.time()
for ep in range(EPOCHS2):
    perm = np.random.permutation(len(train_tensors))
    ep_loss = 0; n = 0
    model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        batch = torch.stack([train_tensors[i] for i in idx]).cuda()
        x_hat, z = model.detect_forward(batch)
        loss = nn.functional.mse_loss(x_hat, batch) + 1e-4 * (z**2).mean()
        opt2.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt2.step()
        ep_loss += loss.item(); n += 1
    sched2.step()
    if (ep+1) % 10 == 0:
        log(f"  Ep {ep+1}: recon_loss={ep_loss/n:.6f} ({time.time()-t0:.0f}s)")

# ============ 评测 ============
log("\n开始评测")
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
            x_hat, _ = model.detect_forward(batch)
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

log("\n=== 汇总（vs iTransformer无预训练 vs CNN-AE vs Chronos-2）===")
log(f"  late 全窗:      {np.mean(auc_late_all):.4f}  (iTrans: 0.822, CNN: 0.851, Chronos2: 0.699)")
log(f"  late 逐通道max: {np.mean(auc_late_max):.4f}  (iTrans: 0.859, CNN: 0.865, Chronos2: 0.780)")
log(f"  late 后半窗:    {np.mean(auc_late_latehalf):.4f}  (iTrans: 0.824, CNN: 0.852, Chronos2: 0.704)")
log(f"  full 全窗:      {np.mean(auc_full_all):.4f}  (iTrans: 0.686, CNN: 0.706, Chronos2: 0.614)")
log(f"  full 逐通道max: {np.mean(auc_full_max):.4f}  (iTrans: 0.719, CNN: 0.712, Chronos2: 0.667)")
log(f"\n参考: ν=0.65")
best = max(np.mean(auc_late_all), np.mean(auc_late_max))
log(f"\n最佳 late: {best:.4f}")
if best > 0.88: log("✅ 预训练显著有效 → 时序基础模型方向成立")
elif best > 0.86: log("✅ 超越从头训练 → 预训练有效")
elif best > 0.84: log("⚠️ 持平从头训练 → 预训练无额外价值但范式成立")
else: log("⚠️ 低于从头训练 → 需调优")

with open("/root/autodl-tmp/pilot/repo/runs/foundation_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_all": float(np.mean(auc_late_all)),
                   "late_max": float(np.mean(auc_late_max)),
                   "late_mean": float(np.mean(auc_late_mean)),
                   "late_latehalf": float(np.mean(auc_late_latehalf)),
                   "full_all": float(np.mean(auc_full_all)),
                   "full_max": float(np.mean(auc_full_max)),
               },
               "config": {"d_model": 128, "layers": 3, "latent": 32,
                          "pretrain_epochs": EPOCHS1, "finetune_epochs": EPOCHS2,
                          "mask_ratio": 0.3, "lr": 1e-3}}, f, indent=2)
log("DONE")
