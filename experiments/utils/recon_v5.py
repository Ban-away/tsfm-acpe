# -*- coding: utf-8 -*-
"""v5：基于 v3 成功 + v4 失败的正则化版。

设计逻辑：
  v3 (AUC=0.58) 成功因为弱训练=隐式正则
  v4 (AUC=0.48) 失败因为强拟合=过拟合
  v5 = v3 架构 + 显式正则 + 早停（斜坡增强验证集 AUC）

核心改进（每条有 v3/v4 对比依据）：
  1. 瓶颈=32（v3 值，v4 放到 64 → 过拟合）
  2. Dropout=0.2（v3/v4 都无 → v5 加防记忆）
  3. 输入噪声 N(0,0.01)（防精确记忆训练值）
  4. 早停：斜坡增强窗当合成退化 → 验证 AUC 每 3 epoch 算一次
     （直接优化检测目标，非重构 loss——v4 证明重构 loss 低≠检测好）
  5. LR：编码器 1e-4（v3 值，v4 降到 1e-5 → 编码器没适应）
  6. 无工况条件（v4 证明条件增加容量→过拟合）
  7. Weight decay=0.1（v3=0.05，v5 加强）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/rft5.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

log("START v5")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

log("加载依赖")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from tsfm_acpe.training.metaref import RampAugmentor
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

log("加载 Chronos-2")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# 移除 InstanceNorm（v3 验证有效）
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

for name, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()
log("InstanceNorm 已移除")

# 数据
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 探测形状
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(ud0["X"][:W].T, dtype=torch.float32).cuda()
gid0 = torch.zeros(ctx0.shape[0], dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S, N_P, D_M = h0.shape
log(f"hidden: ({N_S}, {N_P}, {D_M})")

# ============ 数据准备 ============
log("准备数据")
# 训练：units 2,5,10 的健康窗
train_ctx = []
for u in [2, 5, 10]:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt[:300]:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_ctx.append(torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32))
log(f"训练: {len(train_ctx)} 健康窗")

# 验证：units 16,18 的健康窗 + 斜坡增强版（合成退化）
aug = RampAugmentor(base_rate_per_step=1e-3)  # 中等斜坡
val_healthy, val_synthetic = [], []
for u in [16, 18]:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt[:150]:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            ctx = torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32)
            val_healthy.append(ctx)
            # 斜坡增强=合成退化
            ramped = torch.tensor(aug.apply(X[t-W+1:t+1], 100.0).T, dtype=torch.float32)
            val_synthetic.append(ramped)
log(f"验证: {len(val_healthy)} 健康 + {len(val_synthetic)} 合成退化")

# ============ 模型 ============
LATENT = 32  # v3 值
DROP = 0.2

class RegReconHead(nn.Module):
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
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, -1)
        z = self.bottleneck(pooled)
        x = self.decoder(z)
        return x.reshape(B, self.ns, self.w), z

recon = RegReconHead(N_S, D_M, W, LATENT, DROP).cuda()
log(f"模型: latent={LATENT}, dropout={DROP}")

# ============ 训练 ============
opt = torch.optim.AdamW([
    {"params": pipe.model.parameters(), "lr": 1e-4},
    {"params": recon.parameters(), "lr": 1e-3},
], weight_decay=0.1)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

NOISE_STD = 0.01
EPOCHS = 30; BS = 8
log(f"训练: {EPOCHS} epochs, BS={BS}, noise={NOISE_STD}")

def compute_val_auc():
    """验证 AUC：健康 vs 斜坡增强（合成退化）"""
    pipe.model.eval(); recon.eval()
    errs_h, errs_d = [], []
    with torch.no_grad():
        for ctx in val_healthy:
            ctx = ctx.cuda()
            gid = torch.zeros(N_S, dtype=torch.long).cuda()
            h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
            x_hat, _ = recon(h)
            errs_h.append(((ctx[:N_S,:W] - x_hat)**2).mean().item())
        for ctx in val_synthetic:
            ctx = ctx.cuda()
            gid = torch.zeros(N_S, dtype=torch.long).cuda()
            h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
            x_hat, _ = recon(h)
            errs_d.append(((ctx[:N_S,:W] - x_hat)**2).mean().item())
    pipe.model.train(); recon.train()
    y = np.concatenate([np.zeros(len(errs_h)), np.ones(len(errs_d))])
    s = np.concatenate([errs_h, errs_d])
    return roc_auc_score(y, s) if len(np.unique(y))>1 else 0.0

best_val_auc = 0; best_state = None
t0 = time.time()

for ep in range(EPOCHS):
    perm = np.random.permutation(len(train_ctx))
    ep_loss = 0; n = 0
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]
        B = len(idx)
        ctxs = torch.stack([train_ctx[i] for i in idx]).cuda()  # (B, N_S, W)
        # 输入噪声
        ctxs_noisy = ctxs + torch.randn_like(ctxs) * NOISE_STD
        context = ctxs_noisy.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, z = recon(h)
            loss = nn.functional.mse_loss(x_hat, ctxs) + 0.01 * (z**2).mean()  # 重构+正则
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_loss += loss.item(); n += 1
    sched.step()

    # 每 3 epoch 算验证 AUC
    if (ep + 1) % 3 == 0:
        val_auc = compute_val_auc()
        log(f"Ep {ep+1}: loss={ep_loss/n:.2f} val_AUC={val_auc:.4f} ({time.time()-t0:.0f}s)")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {
                "encoder": {k: v.clone() for k, v in pipe.model.state_dict().items()},
                "decoder": {k: v.clone() for k, v in recon.state_dict().items()},
            }
            log(f"  → 新最佳 val_AUC={val_auc:.4f}（已保存）")

# 恢复最佳模型
if best_state:
    pipe.model.load_state_dict(best_state["encoder"])
    recon.load_state_dict(best_state["decoder"])
    log(f"恢复最佳模型 (val_AUC={best_val_auc:.4f})")

# ============ 评测 ============
log("开始评测")
pipe.model.eval(); recon.eval()
TEST_UNITS = [11, 14, 15, 20]
results = {}; auc_list = []

for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X = ud["X"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    errors = []
    BS_E = 16
    for bi in range(0, len(wt), BS_E):
        wb = wt[bi:bi+BS_E]
        B = len(wb)
        ctxs = torch.stack([torch.tensor(X[t-W+1:t+1].T, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, _ = recon(h)
            err = ((ctxs - x_hat) ** 2).mean(dim=(1, 2)).cpu().numpy()
        errors.extend(err)
    errors = np.array(errors[:len(wt)])
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    af = roc_auc_score(y, errors) if len(np.unique(y))>1 else float("nan")
    al = roc_auc_score(y_l, errors) if len(np.unique(y_l))>1 else float("nan")
    results[u] = {"auc_full": af, "auc_late": al}
    log(f"  u{u}: full={af:.4f} late={al:.4f}")
    if not np.isnan(al): auc_list.append(al)

m = np.mean(auc_list) if auc_list else 0
log(f"均值 late AUC: {m:.4f}")
log(f"v3: 0.584 | v4: 0.476 | ν: 0.65 | z': 0.47")
if m > 0.65: log("✅ 超越 ν")
elif m > 0.58: log("✅ 超越 v3 → 优化有效")
elif m > 0.55: log("⚠️ 与 v3 持平 → 方向对但需更多调优")
else: log("❌ 低于 v3 → 需重新评估")

with open("/root/autodl-tmp/code/runs/recon_v5_results.json", "w") as f:
    json.dump({"results": results, "mean": float(m), "best_val_auc": best_val_auc,
               "config": {"latent": LATENT, "dropout": DROP, "epochs": EPOCHS,
                          "lr_enc": 1e-4, "lr_dec": 1e-3, "wd": 0.1, "noise": NOISE_STD}}, f, indent=2)
log("DONE")
