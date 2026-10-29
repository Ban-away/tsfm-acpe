# -*- coding: utf-8 -*-
"""实验 B：Chronos-2 改进版（移除 InstanceNorm + 重构头 + 归一化），与 CNN-AE 公平对比。

对 Chronos-2 模型本身的三项结构性改进：
1. 移除 InstanceNorm（结构性改动）— 让编码器看到含水平的原始输入
2. 加重构解码器（结构性新增）— 把预测模型改造成异常检测模型
3. 重构目标替代预测目标（训练目标改动）

与 CNN-AE（基线，AUC=0.865）公平对比：
- 同数据划分（train: 2,5,10,16,18; test: 11,14,15,20）
- 同归一化（训练集健康段统计）— v4 没归一化，可能是 0.476 的真凶
- 同训练轮数（50 epoch）和 batch size（64）
- 同评测方式（4 种误差聚合）

唯一区别：编码器是 Chronos-2（预训练 + 微调）vs CNN（从头训练）

判定：
- B ≈ A (0.85+)：预训练有用，时序大模型驱动有效
- B < A 但 > 0.75：预训练部分有用，改进有效但被预训练拖累
- B < 0.60：预训练有害，Chronos-2 架构不适合异常检测
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/chronos_ae.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START Chronos-2 AE (改进版)")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

log("加载依赖")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

log("加载 Chronos-2")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# ============ 改进 1：移除 InstanceNorm ============
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

count = 0
for name, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
        count += 1
log(f"改进1: 移除 {count} 个 InstanceNorm")
pipe.model.train()

# ============ 数据 + 归一化（关键：跟 CNN-AE 一样）============
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, cov_names = adapter.var_names()
N_CH = len(tgt_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")

log("收集训练数据（健康段 cyc<3）")
train_units = [2, 5, 10, 16, 18]
all_train_X = []
train_windows = []
for u in train_units:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    all_train_X.append(X)
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_windows.append(X[t-W+1:t+1])  # (90, 14)

# 归一化（训练集健康段统计）— v4 没做这步！
all_train = np.concatenate(all_train_X, axis=0)
mu = all_train.mean(axis=0)  # (14,)
sigma = all_train.std(axis=0) + 1e-6
log(f"归一化: mu [{mu.min():.2f},{mu.max():.2f}], sigma [{sigma.min():.4f},{sigma.max():.4f}]")

# 探测 Chronos-2 encode 输出形状
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W] - mu) / sigma).T, dtype=torch.float32).cuda()  # (14, 90)
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S, N_P, D_M = h0.shape
log(f"hidden: ({N_S}, {N_P}, {D_M})")

# ============ 改进 2：重构解码器（简单版，避免 v4 过拟合）============
LATENT = 32; DROP = 0.2

class ReconHead(nn.Module):
    """简单重构头：pool patches → bottleneck → decoder。无 FiLM、无条件。"""
    def __init__(self, ns, dm, win, lat, drop):
        super().__init__()
        ind = ns * dm
        outd = ns * win
        self.bottleneck = nn.Sequential(
            nn.Linear(ind, lat), nn.GELU(), nn.Dropout(drop))
        self.decoder = nn.Sequential(
            nn.Linear(lat, 512), nn.GELU(), nn.Dropout(drop),
            nn.Linear(512, outd))
        self.ns, self.w = ns, win
    def forward(self, h):
        # h: (B*ns, patches+2, d_model) → pool patches → (B, ns*d_model)
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, -1)
        z = self.bottleneck(pooled)
        x = self.decoder(z)
        return x.reshape(B, self.ns, self.w), z

recon = ReconHead(N_S, D_M, W, LATENT, DROP).cuda()
log(f"改进2: ReconHead latent={LATENT}, dropout={DROP}")

# 准备训练 tensor（归一化）
train_tensors = []
for w in train_windows:
    w_norm = (w - mu) / sigma  # (90, 14)
    train_tensors.append(torch.tensor(w_norm.T, dtype=torch.float32))  # (14, 90)
log(f"训练: {len(train_tensors)} 窗")

# ============ 训练（分层学习率 + 强正则）============
opt = torch.optim.AdamW([
    {"params": pipe.model.parameters(), "lr": 1e-4},   # 编码器慢（保护预训练）
    {"params": recon.parameters(), "lr": 1e-3},         # 解码器快
], weight_decay=0.1)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
EPOCHS = 50; BS = 64
log(f"训练: {EPOCHS} epochs, BS={BS}, lr_enc=1e-4, lr_dec=1e-3, wd=0.1")

t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_tensors))
    ep_loss = 0; n = 0
    pipe.model.train(); recon.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        B = len(idx)
        ctxs = torch.stack([train_tensors[i] for i in idx]).cuda()  # (B, 14, 90)
        context = ctxs.reshape(B * N_S, W)  # (B*14, 90)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, z = recon(h)
            loss = nn.functional.mse_loss(x_hat, ctxs) + 1e-4 * (z**2).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_loss += loss.item(); n += 1
    sched.step()
    if (ep+1) % 10 == 0:
        log(f"Ep {ep+1}: loss={ep_loss/n:.6f} lr_enc={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)")

# ============ 评测（跟 CNN-AE 一样的 4 种误差聚合）============
log("开始评测")
pipe.model.eval(); recon.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}
auc_late_all = []; auc_late_max = []; auc_late_mean = []; auc_late_latehalf = []
auc_full_all = []; auc_full_max = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    
    all_x = []; all_xhat = []
    BS_E = 32
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        B = len(wb)
        ctxs = torch.stack([
            torch.tensor(((X[t-W+1:t+1] - mu) / sigma).T, dtype=torch.float32)
            for t in wb
        ]).cuda()  # (B, 14, 90)
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, _ = recon(h)
        all_x.append(ctxs.cpu().numpy())
        all_xhat.append(x_hat.cpu().numpy())
    all_x = np.concatenate(all_x, axis=0)[:len(wt)]
    all_xhat = np.concatenate(all_xhat, axis=0)[:len(wt)]
    
    sq = (all_x - all_xhat) ** 2  # (N, 14, 90)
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

log("\n=== 汇总（vs CNN-AE）===")
log(f"  late 全窗:      {np.mean(auc_late_all):.4f}  (CNN-AE: 0.851)")
log(f"  late 逐通道max: {np.mean(auc_late_max):.4f}  (CNN-AE: 0.865)")
log(f"  late 逐通道mean:{np.mean(auc_late_mean):.4f}  (CNN-AE: 0.851)")
log(f"  late 后半窗:    {np.mean(auc_late_latehalf):.4f}  (CNN-AE: 0.852)")
log(f"  full 全窗:      {np.mean(auc_full_all):.4f}  (CNN-AE: 0.706)")
log(f"  full 逐通道max: {np.mean(auc_full_max):.4f}  (CNN-AE: 0.712)")
log(f"\n参考: ν=0.65 | v3=0.584 | v4=0.476 | CNN-AE=0.865")
best = max(np.mean(auc_late_all), np.mean(auc_late_max))
log(f"\n最佳 late: {best:.4f}")
if best > 0.80: log("✅ Chronos-2 改进有效 → 时序大模型驱动成立")
elif best > 0.70: log("⚠️ 有效但低于 CNN-AE → 预训练部分拖累")
elif best > 0.60: log("⚠️ 弱信号 → 需更多训练/调优")
else: log("❌ Chronos-2 预训练有害 → 架构不适合异常检测")

with open("/root/autodl-tmp/pilot/repo/runs/chronos_ae_results.json", "w") as f:
    json.dump({"results": results,
               "summary": {
                   "late_all": float(np.mean(auc_late_all)),
                   "late_max": float(np.mean(auc_late_max)),
                   "late_mean": float(np.mean(auc_late_mean)),
                   "late_latehalf": float(np.mean(auc_late_latehalf)),
                   "full_all": float(np.mean(auc_full_all)),
                   "full_max": float(np.mean(auc_full_max)),
               },
               "config": {"epochs": EPOCHS, "bs": BS, "latent": LATENT, "drop": DROP,
                          "lr_enc": 1e-4, "lr_dec": 1e-3, "wd": 0.1}}, f, indent=2)
log("DONE")
