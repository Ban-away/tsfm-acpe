# -*- coding: utf-8 -*-
"""实验 G：双 attention iTransformer（结构性改进）。

基于 iTransformer 时序模型架构，做结构性改进：
1. 加 patch attention（原始 iTransformer 无，整窗 1 token 丢失时序局部信息）
   → 每变量拆成 9 个 patch token → patch 间 attention → 捕捉时序局部模式
2. 保留 variable attention（iTransformer 原有，变量间耦合）
3. 加 bottleneck + 重构头（异常检测适配）

原始 iTransformer：Linear(90, d_model) → 14 token → variable attention
改进版：patch(10) → 14*9 token → patch attention → pool → 14 token → variable attention

满足：基于时序模型架构（iTransformer）+ 对模型本身结构性改进（双 attention）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/dual_attn.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START 双 attention iTransformer")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
W = 90; STRIDE = 60; N_CYC = 3; PATCH = 10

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
log(f"通道: {N_CH} 传感器, patch_size={PATCH}, n_patches={W//PATCH}")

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

train_tensors = []
for w in train_windows:
    w_norm = (w - mu) / sigma
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))
log(f"训练: {len(train_tensors)} 窗")

# ============ 双 attention iTransformer ============
class DualAttentioniTrans(nn.Module):
    """双 attention iTransformer：patch attention + variable attention。
    
    结构性改进（相对原始 iTransformer）：
    1. patch attention（新增）：每变量拆成 n_patches 个 token，patch 间 attention
       → 捕捉时序局部模式（原始 iTransformer 整窗 1 token，丢失时序内信息）
    2. variable attention（保留）：iTransformer 原有的变量间 attention
    3. bottleneck + 重构头（新增）：异常检测适配
    """
    def __init__(self, n_ch=14, win=90, patch_size=10, d_model=128, nhead=4,
                 n_patch_layers=2, n_var_layers=2, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch
        self.patch_size = patch_size
        self.n_patches = win // patch_size
        self.d_model = d_model
        
        # Patch embedding
        self.patch_embed = nn.Linear(patch_size, d_model)
        self.patch_pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        
        # 阶段1：patch attention（时序内）
        patch_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.patch_encoder = nn.TransformerEncoder(patch_layer, n_patch_layers)
        
        # 阶段2：variable attention（变量间，iTransformer 原有）
        self.var_pos = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        var_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.var_encoder = nn.TransformerEncoder(var_layer, n_var_layers)
        
        # Bottleneck + 重构头
        self.to_latent = nn.Sequential(
            nn.Linear(n_ch * d_model, latent), nn.GELU(), nn.Dropout(drop))
        self.from_latent = nn.Linear(latent, n_ch * d_model)
        self.recon = nn.Linear(d_model, win)
    
    def forward(self, x):
        # x: (B, 14, 90)
        B = x.shape[0]
        # Patch: (B, 14, 90) → (B, 14, 9, 10) → (B*14, 9, 10)
        x = x.unfold(-1, self.patch_size, self.patch_size)  # (B, 14, 9, 10)
        x = x.reshape(B * self.n_ch, self.n_patches, self.patch_size)
        
        # Patch embed + attention
        h = self.patch_embed(x) + self.patch_pos  # (B*14, 9, d_model)
        h = self.patch_encoder(h)  # (B*14, 9, d_model)
        
        # Pool patches → 1 token per variable
        h = h.mean(dim=1)  # (B*14, d_model)
        h = h.reshape(B, self.n_ch, self.d_model)  # (B, 14, d_model)
        
        # Variable attention
        h = h + self.var_pos
        h = self.var_encoder(h)  # (B, 14, d_model)
        
        # Bottleneck
        h_flat = h.reshape(B, -1)
        z = self.to_latent(h_flat)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        x_hat = self.recon(h_dec)  # (B, 14, 90)
        return x_hat, z

model = DualAttentioniTrans(n_ch=N_CH, win=W, patch_size=PATCH, d_model=128, nhead=4,
                            n_patch_layers=2, n_var_layers=2, latent=32, drop=0.1).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: DualAttentioniTrans, {n_params} params, patch+var 双 attention")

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

# ============ 评测 ============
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

log("\n=== 汇总（vs iTransformer原始 vs CNN-AE）===")
log(f"  late 全窗:      {np.mean(auc_late_all):.4f}  (iTrans: 0.822, CNN: 0.851)")
log(f"  late 逐通道max: {np.mean(auc_late_max):.4f}  (iTrans: 0.859, CNN: 0.865)")
log(f"  late 后半窗:    {np.mean(auc_late_latehalf):.4f}  (iTrans: 0.824, CNN: 0.852)")
log(f"  full 全窗:      {np.mean(auc_full_all):.4f}  (iTrans: 0.686, CNN: 0.706)")
log(f"  full 逐通道max: {np.mean(auc_full_max):.4f}  (iTrans: 0.719, CNN: 0.712)")
log(f"\n参考: ν=0.65 | iTrans原始=0.859 | CNN-AE=0.865")
best = max(np.mean(auc_late_all), np.mean(auc_late_max))
best_full = np.mean(auc_full_max)
log(f"\n最佳 late: {best:.4f} | full_max: {best_full:.4f}")
if best > 0.87 and best_full > 0.73: log("✅ 双 attention 改进有效 → 超越所有基线")
elif best > 0.86: log("✅ late 提升但 full 待优化")
elif best > 0.84: log("⚠️ 持平基线 → 改进有限")
else: log("⚠️ 低于基线 → 需调优")

with open("/root/autodl-tmp/pilot/repo/runs/dual_attn_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_all": float(np.mean(auc_late_all)),
                   "late_max": float(np.mean(auc_late_max)),
                   "late_mean": float(np.mean(auc_late_mean)),
                   "late_latehalf": float(np.mean(auc_late_latehalf)),
                   "full_all": float(np.mean(auc_full_all)),
                   "full_max": float(np.mean(auc_full_max)),
               },
               "config": {"d_model": 128, "n_patch_layers": 2, "n_var_layers": 2,
                          "patch_size": PATCH, "latent": 32, "lr": 1e-3}}, f, indent=2)
log("DONE")
