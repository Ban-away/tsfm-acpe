# -*- coding: utf-8 -*-
"""快速测试：移除 InstanceNorm + 全量微调 + 重构目标。

核心假设（与前 7 次失败的本质区别）：
  - 移除 InstanceNorm → 编码器看到含水平的原始输入
  - 重构目标（非预测）→ 奖励编码器保留水平（预测目标奖励删除水平）
  - 全量微调 → 编码器权重适应新输入分布 + 新目标
  - 瓶颈层 → 强制压缩，防止平凡记忆
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/root/autodl-tmp/code/src")
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3

print("=== 1. 加载 Chronos-2 ===")
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
from chronos.chronos2.pipeline import Chronos2Dataset, DatasetMode
from torch.utils.data import DataLoader
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# ============ 2. 移除 InstanceNorm ============
class IdentityNorm(nn.Module):
    """替代 InstanceNorm：不归一化，保留原始水平信息。接口兼容。"""
    def forward(self, x, loc_scale=None):
        loc = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        scale = torch.ones(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        return x, (loc, scale)
    def inverse(self, x, loc_scale):
        return x

replaced = 0
for name, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = name.split('.')
        parent = pipe.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
        replaced += 1
        print(f"  替换 {name}")
print(f"  共替换 {replaced} 个 InstanceNorm → IdentityNorm")

pipe.model.train()  # 训练模式

# ============ 3. 重构架构：编码器 → 瓶颈 → 解码器 ============
# 先探测隐藏状态形状
cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
tgt_names, _ = adapter.var_names()
N_CH = len(tgt_names)

ud0 = adapter.load_unit(16)
X0 = ud0["X"]
test_input = [{"target": X0[:90].T.astype(np.float32), "past_covariates": {}}]
ds0 = Chronos2Dataset(test_input, context_length=W, prediction_length=0,
                      batch_size=1, output_patch_size=pipe.model_output_patch_size,
                      mode=DatasetMode.TEST)
b0 = next(iter(DataLoader(ds0, batch_size=None, num_workers=0)))
print(f"  context shape: {b0['context'].shape}")

with torch.enable_grad():
    enc_out = pipe.model.encode(
        context=b0["context"].cuda().float(),
        group_ids=b0["group_ids"].cuda())
h0 = enc_out[0].last_hidden_state
N_SERIES, N_PATCH, D_MODEL = h0.shape[0], h0.shape[1], h0.shape[2]
print(f"  hidden: (series={N_SERIES}, patches={N_PATCH}, d_model={D_MODEL})")

# 瓶颈 + 解码器
LATENT = 32  # 强压缩
class ReconHead(nn.Module):
    def __init__(self, n_series, d_model, win, latent):
        super().__init__()
        in_dim = n_series * d_model
        self.encoder = nn.Sequential(nn.Linear(in_dim, latent), nn.GELU())
        self.decoder = nn.Sequential(
            nn.Linear(latent, in_dim), nn.GELU(),
            nn.Linear(in_dim, n_series * win))
        self.ns, self.dm, self.w = n_series, d_model, win
    def forward(self, h):
        # h: (n_series, patches+2, d_model) → pool patches → (n_series, d_model)
        pooled = h[:, :-2, :].mean(dim=1)  # (n_series, d_model)
        flat = pooled.reshape(1, -1)  # (1, n_series*d_model)
        z = self.encoder(flat)  # (1, latent)
        x_hat = self.decoder(z)  # (1, n_series*win)
        return x_hat.reshape(self.ns, self.w), z

recon_head = ReconHead(N_SERIES, D_MODEL, W, LATENT).cuda()

# ============ 4. 训练数据 ============
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
train_windows = []
for u in [16, 18, 2, 5, 10]:  # calib + train 机组
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_windows.append({"target": X[t-W+1:t+1].T.astype(np.float32),
                                  "past_covariates": {}})
print(f"  训练窗: {len(train_windows)}")

# ============ 5. 训练 ============
opt = torch.optim.AdamW(
    list(pipe.model.parameters()) + list(recon_head.parameters()),
    lr=1e-4, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

EPOCHS = 30; BS = 1
print(f"\n=== 5. 训练 {EPOCHS} epochs (编码器+瓶颈+解码器 全量微调, 逐窗) ===")
t0 = time.time()
for ep in range(EPOCHS):
    np.random.shuffle(train_windows)
    ep_loss = 0; n_batches = 0
    for i in range(0, len(train_windows), BS):
        bw = train_windows[i:i+BS]
        ds = Chronos2Dataset(bw, context_length=W, prediction_length=0,
                             batch_size=len(bw), output_patch_size=pipe.model_output_patch_size,
                             mode=DatasetMode.TEST)
        b = next(iter(DataLoader(ds, batch_size=None, num_workers=0)))
        context = b["context"].cuda().float()
        group_ids = b["group_ids"].cuda()

        with torch.enable_grad():
            enc_out = pipe.model.encode(context=context, group_ids=group_ids)
            h = enc_out[0].last_hidden_state  # (n_series, patches+2, d_model)
            x_hat, z = recon_head(h)  # (n_series, W), (1, latent)

            # 重构目标 = context 前 n_series 行（原始传感器值，未归一化）
            x_target = context[:N_SERIES, :W]  # (n_series, W)
            loss_recon = nn.functional.mse_loss(x_hat, x_target)
            loss_kl = 0.01 * (z ** 2).mean()  # 轻正则
            loss = loss_recon + loss_kl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
            opt.step()
        ep_loss += loss_recon.item(); n_batches += 1
    sched.step()
    if (ep+1) % 5 == 0:
        print(f"  Ep {ep+1}: recon_loss={ep_loss/n_batches:.6f} ({time.time()-t0:.0f}s)")

# ============ 6. 评测 ============
print(f"\n=== 6. 评测 ===")
pipe.model.eval()
TEST_UNITS = [11, 14, 15, 20]
print(f"{'机组':<8} {'重构AUC全':<12} {'重构AUC后':<12} {'ν参考':<8} {'z\'参考':<8}")
print("-"*52)
print(f"{'(基线)':<16} {'':<12} {'':<12} {'0.65':<8} {'0.47':<8}")
print("-"*52)

results = {}; auc_list = []
for u in TEST_UNITS:
    ud = adapter.load_unit(u)
    X, cyc = ud["X"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    errors = []
    BS_EVAL = 16
    for i in range(0, len(wt), BS_EVAL):
        wb = wt[i:i+BS_EVAL]
        inputs = [{"target": X[t-W+1:t+1].T.astype(np.float32), "past_covariates": {}} for t in wb]
        ds = Chronos2Dataset(inputs, context_length=W, prediction_length=0,
                             batch_size=len(inputs), output_patch_size=pipe.model_output_patch_size,
                             mode=DatasetMode.TEST)
        b = next(iter(DataLoader(ds, batch_size=None, num_workers=0)))
        with torch.no_grad():
            enc_out = pipe.model.encode(
                context=b["context"].cuda().float(),
                group_ids=b["group_ids"].cuda())
            h = enc_out[0].last_hidden_state
            x_hat, _ = recon_head(h)
            x_target = b["context"][:N_SERIES, :W].cuda().float()
            err = ((x_target - x_hat) ** 2).mean(dim=(0, 1)).item()
        errors.append(err)
        if i == 0:  # 第一个 batch 每窗单独算
            pass
    # 逐窗误差（重算，batch=1）
    errors = []
    for t in wt:
        inputs = [{"target": X[t-W+1:t+1].T.astype(np.float32), "past_covariates": {}}]
        ds = Chronos2Dataset(inputs, context_length=W, prediction_length=0,
                             batch_size=1, output_patch_size=pipe.model_output_patch_size,
                             mode=DatasetMode.TEST)
        b = next(iter(DataLoader(ds, batch_size=None, num_workers=0)))
        with torch.no_grad():
            enc_out = pipe.model.encode(
                context=b["context"].cuda().float(),
                group_ids=b["group_ids"].cuda())
            h = enc_out[0].last_hidden_state
            x_hat, _ = recon_head(h)
            x_target = b["context"][:N_SERIES, :W].cuda().float()
            err = ((x_target - x_hat) ** 2).mean().item()
        errors.append(err)
    errors = np.array(errors)
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    y = (wt + 1) >= t_s
    y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
    af = roc_auc_score(y, errors) if len(np.unique(y)) > 1 else float("nan")
    al = roc_auc_score(y_l, errors) if len(np.unique(y_l)) > 1 else float("nan")
    results[u] = {"auc_full": af, "auc_late": al}
    print(f"  u{u:<6} {af:<12.4f} {al:<12.4f}")
    if not np.isnan(al): auc_list.append(al)

m = np.mean(auc_list) if auc_list else 0
print("-"*52)
print(f"  均值    {'':<12} {m:<12.4f}")
print(f"\n  重构 AUC: {m:.4f} | ν: 0.65 | z': 0.47")
if m > 0.65: print("  ✅ 超越 ν → 模型改进有效")
elif m > 0.6: print("  ✅ 有效信号 → 可优化到 ν 水平以上")
elif m > 0.55: print("  ⚠️ 弱信号 → 需调优")
else: print("  ❌ 仍盲")

out = "/root/autodl-tmp/code/runs/recon_finetune_results.json"
with open(out, "w") as f: json.dump({"results": results, "mean": float(m)}, f, indent=2)
print(f"结果: {out}")
