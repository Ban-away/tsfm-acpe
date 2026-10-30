# -*- coding: utf-8 -*-
"""实验 D：iTransformer-Cond（工况作为额外 token），验证工况条件能否提升早期检测。

基线 iTransformer: late_max=0.859, full_max=0.719
瓶颈：full AUC 0.69（早期检测弱 = 工况切换误报）

改进：工况（alt, Mach, TRA, T2）作为 1 个额外 token 加入 transformer
- 通过 attention 自然影响传感器 token
- 参数量极小（4*128=512），过拟合风险低
- 符合 iTransformer "变量当 token" 设计哲学

判定：
- full_max > 0.75：工况条件有效 → 早期检测提升
- full_max ≈ 0.72：工况条件无效 → 工况不是瓶颈
- full_max < 0.72：工况条件过拟合
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/itrans_cond.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START iTransformer-Cond")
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
N_CH = len(tgt_names); N_W = len(cov_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
log(f"通道: {N_CH} 传感器 + {N_W} 工况 ({cov_names})")

# ============ 数据 + 双归一化（传感器 + 工况）============
log("收集训练数据")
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

# 传感器归一化
all_X = np.concatenate(all_train_X, axis=0)
mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
# 工况归一化
all_W = np.concatenate(all_train_W, axis=0)
mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6
log(f"传感器归一化: mu [{mu_x.min():.2f},{mu_x.max():.2f}]")
log(f"工况归一化: mu [{mu_w.min():.2f},{mu_w.max():.2f}], sigma [{sigma_w.min():.4f},{sigma_w.max():.4f}]")

# 转 tensor
train_tensors = []
for x_w, w_w in train_data:
    xn = (x_w - mu_x) / sigma_x  # (90, 14)
    wn = (w_w - mu_w) / sigma_w  # (4,)
    train_tensors.append((torch.tensor(xn.T, dtype=torch.float32),  # (14, 90)
                          torch.tensor(wn, dtype=torch.float32)))    # (4,)
log(f"训练: {len(train_tensors)} 窗")

# ============ iTransformer-Cond ============
class iTransformerCond(nn.Module):
    """iTransformer + 工况 token。
    
    改进点：
    1. 工况作为额外 token 加入 transformer（工况也是"变量"）
    2. 通过 attention 自然影响传感器表示
    3. 重构只用传感器 token
    """
    def __init__(self, n_ch=14, win=90, cond_dim=4, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1):
        super().__init__()
        self.n_ch = n_ch
        self.var_embed = nn.Linear(win, d_model)
        self.cond_embed = nn.Linear(cond_dim, d_model)  # 工况 → 1 token
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch + 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        self.to_latent = nn.Sequential(
            nn.Linear(n_ch * d_model, latent), nn.GELU(), nn.Dropout(drop))
        self.from_latent = nn.Linear(latent, n_ch * d_model)
        self.recon = nn.Linear(d_model, win)
        self.d_model = d_model
    
    def forward(self, x, cond):
        # x: (B, 14, 90), cond: (B, 4)
        B = x.shape[0]
        h_var = self.var_embed(x)  # (B, 14, d_model)
        h_cond = self.cond_embed(cond).unsqueeze(1)  # (B, 1, d_model)
        h = torch.cat([h_var, h_cond], dim=1)  # (B, 15, d_model)
        h = h + self.pos_embed
        h = self.encoder(h)  # (B, 15, d_model)
        # 只用传感器 token 做 bottleneck
        h_var = h[:, :self.n_ch, :]  # (B, 14, d_model)
        h_flat = h_var.reshape(B, -1)
        z = self.to_latent(h_flat)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        x_hat = self.recon(h_dec)
        return x_hat, z

model = iTransformerCond(n_ch=N_CH, win=W, cond_dim=N_W, d_model=128, nhead=4, num_layers=3, latent=32, drop=0.1).cuda()
n_params = sum(p.numel() for p in model.parameters())
log(f"模型: iTransformer-Cond, {n_params} params, 工况 token")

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
        batch_x = torch.stack([train_tensors[i][0] for i in idx]).cuda()  # (B, 14, 90)
        batch_w = torch.stack([train_tensors[i][1] for i in idx]).cuda()  # (B, 4)
        x_hat, z = model(batch_x, batch_w)
        loss = nn.functional.mse_loss(x_hat, batch_x) + 1e-4 * (z**2).mean()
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
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    all_x = []; all_xhat = []
    BS_E = 64
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        B = len(wb)
        batch_x = torch.stack([
            torch.tensor(((X[t-W+1:t+1] - mu_x) / sigma_x).T, dtype=torch.float32)
            for t in wb
        ]).cuda()
        batch_w = torch.stack([
            torch.tensor((Wm[t-W+1:t+1].mean(axis=0) - mu_w) / sigma_w, dtype=torch.float32)
            for t in wb
        ]).cuda()
        with torch.no_grad():
            x_hat, _ = model(batch_x, batch_w)
        all_x.append(batch_x.cpu().numpy())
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

log("\n=== 汇总（vs iTransformer基线 vs CNN-AE）===")
log(f"  late 全窗:      {np.mean(auc_late_all):.4f}  (iTrans: 0.822, CNN: 0.851)")
log(f"  late 逐通道max: {np.mean(auc_late_max):.4f}  (iTrans: 0.859, CNN: 0.865)")
log(f"  late 后半窗:    {np.mean(auc_late_latehalf):.4f}  (iTrans: 0.824, CNN: 0.852)")
log(f"  full 全窗:      {np.mean(auc_full_all):.4f}  (iTrans: 0.686, CNN: 0.706)")
log(f"  full 逐通道max: {np.mean(auc_full_max):.4f}  (iTrans: 0.719, CNN: 0.712)")
log(f"\n参考: ν=0.65 | CNN-AE=0.865 | iTrans=0.859")
best_full = np.mean(auc_full_max)
best_late = max(np.mean(auc_late_all), np.mean(auc_late_max))
log(f"\n最佳 late: {best_late:.4f} | 最佳 full_max: {best_full:.4f}")
if best_full > 0.75: log("✅ 工况条件有效 → 早期检测提升")
elif best_full > 0.72: log("⚠️ 微弱提升 → 工况部分有效")
else: log("❌ 工况条件无效/过拟合")

with open("/root/autodl-tmp/pilot/repo/runs/itrans_cond_results.json", "w") as f:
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
                          "latent": 32, "cond_dim": N_W, "lr": 1e-3}}, f, indent=2)
log("DONE")
