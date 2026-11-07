# -*- coding: utf-8 -*-
"""重构微调优化版 v4。

v3 结果：u11 AUC=0.584（首次 > 0.55），方向正确但信号弱。
优化方向（每条有理论依据）：

1. 批量训练 BS=8 → 8x 加速 → 支持 50 epoch
2. 全部健康窗（~3000+）→ 编码器见更多正常模式 → 更好泛化
3. 瓶颈 64 维（v3=32 太窄）→ 保留更多健康信息
4. 分层学习率：编码器 1e-5（保护预训练权重）+ 解码器 1e-3（快速收敛）
5. 工况条件化解码器（SA-CVAE 式）→ 不同工况不同重构基准 → 降误报
6. Warmup 5 epoch + Cosine 衰减 → 稳定初期（编码器权重失配期）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/rft4_debug.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START v4 优化版")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3; N_CH = 14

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

# ============ 移除 InstanceNorm ============
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

count = 0
for name, mod in pipe.model.named_modules():
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
        count += 1
log(f"替换 {count} 个 InstanceNorm")
pipe.model.train()

# ============ 数据 ============
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, cov_names = adapter.var_names()
N_CH = len(tgt_names); N_W = len(cov_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 探测隐藏状态形状
ud0 = adapter.load_unit(16)
ctx0 = torch.tensor(ud0["X"][:90].T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    enc_out = pipe.model.encode(context=ctx0, group_ids=gid0)
h0 = enc_out[0].last_hidden_state
N_SERIES, N_PATCH, D_MODEL = h0.shape
log(f"hidden: ({N_SERIES}, {N_PATCH}, {D_MODEL})")

# 收集全部健康窗 + 工况
log("收集训练数据")
train_ctxs, train_conds = [], []
for u in [2, 5, 10, 16, 18]:  # train + calib
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_ctxs.append(torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32))
            train_conds.append(torch.tensor(Wm[t-W+1:t+1].mean(axis=0), dtype=torch.float32))
log(f"训练数据: {len(train_ctxs)} 窗, 工况维度 {N_W}")

# ============ 重构头（瓶颈 + 条件解码器）============
LATENT = 64  # v3 的 32 → 64（放宽压缩，保留更多健康信息）

class CondReconHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim):
        super().__init__()
        ind = ns * dm
        outd = ns * win
        self.bottleneck = nn.Sequential(nn.Linear(ind, lat), nn.GELU(), nn.Linear(lat, lat))
        # 工况条件进解码器（FiLM 式：γ, β 调制）
        self.cond_proj = nn.Linear(cond_dim, lat * 2)
        self.decoder = nn.Sequential(
            nn.Linear(lat, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, outd))
        self.ns, self.dm, self.w = ns, dm, win

    def forward(self, h, cond):
        # h: (B*ns, patches+2, d_model) → pool → (B, ns*d_model)
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, -1)
        z = self.bottleneck(pooled)  # (B, lat)
        # FiLM: 工况调制
        cb = self.cond_proj(cond)  # (B, lat*2)
        gamma, beta = cb[:, :z.shape[1]], cb[:, z.shape[1]:]
        z = z * (1 + gamma) + beta  # 条件调制
        x_hat = self.decoder(z)
        return x_hat.reshape(B, self.ns, self.w), z

recon_head = CondReconHead(N_SERIES, D_MODEL, W, LATENT, N_W).cuda()
log(f"CondReconHead: latent={LATENT}, cond_dim={N_W}")

# ============ 训练 ============
# 分层学习率：编码器慢（保护预训练）+ 解码器快（快速收敛）
opt = torch.optim.AdamW([
    {"params": pipe.model.parameters(), "lr": 1e-5},   # 编码器
    {"params": recon_head.parameters(), "lr": 1e-3},    # 解码器
], weight_decay=0.05)

EPOCHS = 50; BS = 8
n_batches = (len(train_ctxs) + BS - 1) // BS
warmup_epochs = 5

def lr_scale(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(EPOCHS - warmup_epochs, 1)
    return 0.5 * (1 + np.cos(np.pi * progress))

sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
log(f"开始训练: {EPOCHS} epochs, BS={BS}, {len(train_ctxs)} 窗, {n_batches} batch/epoch")
t0 = time.time()

for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_ctxs))
    ep_loss = 0; ep_batches = 0
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        B = len(idx)
        # 构造批量 context: (B*N_CH, W)
        ctx_batch = torch.stack([train_ctxs[i] for i in idx]).cuda()  # (B, N_CH, W)
        cond_batch = torch.stack([train_conds[i] for i in idx]).cuda()  # (B, N_W)
        context = ctx_batch.reshape(B * N_CH, W)  # (B*N_CH, W)
        group_ids = torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH)

        with torch.enable_grad():
            enc_out = pipe.model.encode(context=context, group_ids=group_ids)
            h = enc_out[0].last_hidden_state  # (B*N_CH, patches+2, d_model)
            x_hat, z = recon_head(h, cond_batch)  # (B, N_CH, W), (B, lat)
            x_target = ctx_batch  # (B, N_CH, W)
            loss_recon = nn.functional.mse_loss(x_hat, x_target)
            loss_reg = 0.001 * (z ** 2).mean()  # 轻正则防过拟合
            loss = loss_recon + loss_reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_loss += loss_recon.item(); ep_batches += 1
    sched.step()
    if (ep + 1) % 5 == 0 or ep == 0:
        log(f"Ep {ep+1}/{EPOCHS}: recon={ep_loss/ep_batches:.4f} lr_enc={opt.param_groups[0]['lr']:.2e} lr_dec={opt.param_groups[1]['lr']:.2e} ({time.time()-t0:.0f}s)")

# ============ 评测（批量）============
log("开始评测")
pipe.model.eval()
TEST_UNITS = [11, 14, 15, 20]

results = {}; auc_list = []
for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    errors = []
    BS_EVAL = 16
    for bi in range(0, len(wt), BS_EVAL):
        wb = wt[bi:bi+BS_EVAL]
        B = len(wb)
        ctx_b = torch.stack([torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32) for t in wb]).cuda()
        cond_b = torch.stack([torch.tensor(Wm[t-W+1:t+1].mean(0) if 'Wm' in dir() else np.zeros(N_W), dtype=torch.float32) for t in wb]).cuda()
        context = ctx_b.reshape(B * N_CH, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH)
        with torch.no_grad():
            enc_out = pipe.model.encode(context=context, group_ids=gid)
            h = enc_out[0].last_hidden_state
            x_hat, _ = recon_head(h, cond_b)
            err = ((ctx_b - x_hat) ** 2).mean(dim=(1, 2)).cpu().numpy()
        errors.extend(err)
    errors = np.array(errors[:len(wt)])
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    af = roc_auc_score(y, errors) if len(np.unique(y)) > 1 else float("nan")
    al = roc_auc_score(y_l, errors) if len(np.unique(y_l)) > 1 else float("nan")
    results[u] = {"auc_full": af, "auc_late": al}
    log(f"  u{u}: full={af:.4f} late={al:.4f} (n={len(wt)})")
    if not np.isnan(al): auc_list.append(al)

m = np.mean(auc_list) if auc_list else 0
log(f"均值 late AUC: {m:.4f}")
log(f"v3 参考: 0.584 | ν: 0.65 | z': 0.47")
if m > 0.65: log("✅ 超越 ν")
elif m > 0.6: log("✅ 有效信号 → 可进一步优化")
elif m > 0.55: log("⚠️ 弱信号 → 需更多训练")
else: log("❌ 无信号")

with open("/root/autodl-tmp/code/runs/recon_ft_v4_results.json", "w") as f:
    json.dump({"results": results, "mean": float(m), "config": {"epochs": EPOCHS, "bs": BS, "latent": LATENT, "lr_enc": 1e-5, "lr_dec": 1e-3}}, f, indent=2)
log("DONE")
