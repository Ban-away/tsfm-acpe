# -*- coding: utf-8 -*-
"""重构微调探针 v3：逐步调试 + 文件进度 + 简化管道。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/rft_debug.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

log("加载 tsfm_acpe")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

log("加载 chronos")
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
log("chronos 加载完成")

# 移除 InstanceNorm
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        loc = torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype)
        scale = torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype)
        return x, (loc, scale)
    def inverse(self, x, loc_scale): return x

log("查找 InstanceNorm")
count = 0
for name, mod in pipe.model.named_modules():
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
        count += 1
        log(f"  替换 {name}")
log(f"替换 {count} 个 InstanceNorm")

pipe.model.train()
log("model.train() 完成")

# 加载数据
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, _ = adapter.var_names()
N_CH = len(tgt_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
log(f"数据加载完成, {N_CH} 通道")

# 探测形状（直接构造 context，不用 Chronos2Dataset）
log("探测形状")
ud0 = adapter.load_unit(16)
X0 = ud0["X"]
# Chronos-2 的 context 格式：(n_series, context_length)
# target: (14, 90) → 直接作为 context
context0 = torch.tensor(X0[:90].T, dtype=torch.float32).cuda()  # (14, 90)
group_ids0 = torch.zeros(14, dtype=torch.long).cuda()  # 所有 series 同组

log(f"context shape: {context0.shape}")
with torch.enable_grad():
    enc_out = pipe.model.encode(context=context0, group_ids=group_ids0)
h0 = enc_out[0].last_hidden_state
N_SERIES, N_PATCH, D_MODEL = h0.shape
log(f"hidden: ({N_SERIES}, {N_PATCH}, {D_MODEL})")

# 重构头
LATENT = 32
class ReconHead(nn.Module):
    def __init__(self, ns, dm, win, lat):
        super().__init__()
        ind = ns * dm
        self.enc = nn.Sequential(nn.Linear(ind, lat), nn.GELU())
        self.dec = nn.Sequential(nn.Linear(lat, ind), nn.GELU(), nn.Linear(ind, ns * win))
        self.ns, self.dm, self.w = ns, dm, win
    def forward(self, h):
        pooled = h[:, :-2, :].mean(dim=1)
        flat = pooled.reshape(1, -1)
        z = self.enc(flat)
        x = self.dec(z)
        return x.reshape(self.ns, self.w), z

recon_head = ReconHead(N_SERIES, D_MODEL, W, LATENT).cuda()
log(f"ReconHead 创建完成")

# 训练数据
train_data = []
for u in [16, 18, 2, 5, 10]:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt[:200]:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            ctx = torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32).cuda()
            train_data.append(ctx)
log(f"训练数据: {len(train_data)} 窗")

# 训练
opt = torch.optim.AdamW(
    list(pipe.model.parameters()) + list(recon_head.parameters()),
    lr=1e-4, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
EPOCHS = 20
log(f"开始训练 {EPOCHS} epochs")
t0 = time.time()

for ep in range(EPOCHS):
    np.random.shuffle(train_data)
    ep_loss = 0
    for ctx in train_data:
        group_ids = torch.zeros(N_SERIES, dtype=torch.long).cuda()
        with torch.enable_grad():
            enc_out = pipe.model.encode(context=ctx, group_ids=group_ids)
            h = enc_out[0].last_hidden_state
            x_hat, z = recon_head(h)
            x_target = ctx[:N_SERIES, :W]
            loss = nn.functional.mse_loss(x_hat, x_target) + 0.01 * (z**2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_loss += loss.item()
    sched.step()
    avg = ep_loss / len(train_data)
    log(f"Ep {ep+1}: loss={avg:.6f} ({time.time()-t0:.0f}s)")

# 评测
log("开始评测")
pipe.model.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}; auc_list = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    errors = []
    for t in wt:
        ctx = torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32).cuda()
        gid = torch.zeros(N_SERIES, dtype=torch.long).cuda()
        with torch.no_grad():
            enc_out = pipe.model.encode(context=ctx, group_ids=gid)
            h = enc_out[0].last_hidden_state
            x_hat, _ = recon_head(h)
            x_target = ctx[:N_SERIES, :W]
            err = ((x_target - x_hat)**2).mean().item()
        errors.append(err)
    errors = np.array(errors)
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt+1) >= t_s
    y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
    af = roc_auc_score(y, errors) if len(np.unique(y))>1 else float("nan")
    al = roc_auc_score(y_l, errors) if len(np.unique(y_l))>1 else float("nan")
    results[u] = {"auc_full": af, "auc_late": al}
    log(f"  u{u}: full={af:.4f} late={al:.4f}")
    if not np.isnan(al): auc_list.append(al)

m = np.mean(auc_list) if auc_list else 0
log(f"均值 late AUC: {m:.4f}")
log(f"ν参考: 0.65 | z'参考: 0.47")
if m > 0.65: log("✅ 超越 ν")
elif m > 0.6: log("✅ 有效信号")
elif m > 0.55: log("⚠️ 弱信号")
else: log("❌ 仍盲")

with open("/root/autodl-tmp/code/runs/recon_ft_results.json", "w") as f:
    json.dump({"results": results, "mean": float(m)}, f, indent=2)
log("DONE")
