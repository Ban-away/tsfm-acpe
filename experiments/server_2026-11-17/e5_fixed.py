# -*- coding: utf-8 -*-
"""E5: 瞬态工况稳健性实验。
GT-SysID 33条.mat → 降采样1Hz → Chronos-FRD with FiLM(PLA条件化)
对比稳态vs瞬态段的误报率。
用法: python e5_transient.py --gpu 0
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse
import scipy.io as sio
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
GT_DIR = "/root/autodl-tmp/data/GT-SysID"
OUT_DIR = "/root/autodl-tmp/logs_results/E5_瞬态工况"
os.makedirs(OUT_DIR, exist_ok=True)

# C0配置
W=60; STR=60; EP=300; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

# GT-SysID传感器变量（5个）和工况变量（3个）
SENSORS = ["Fnet", "Wf", "N1", "N2", "T45"]
CONDS = ["PLA", "Mach", "Alt"]
N_S = len(SENSORS)
N_W = len(CONDS)

def load_mat(fp, downsample=67):
    """加载.mat文件，降采样到~1Hz。"""
    d = sio.loadmat(fp)
    data = {}
    for k in SENSORS + CONDS:
        if k in d:
            v = d[k].flatten()
            data[k] = v[::downsample]  # 降采样
    return data

def make_windows(data, W, STR):
    """创建窗口。返回 (n_windows, N_S, W) 传感器 + (n_windows, N_W) 工况均值。"""
    n = len(data["Fnet"])
    if n < W:
        return None, None, None
    
    windows_X = []
    windows_W = []
    is_transient = []
    
    for t in range(W-1, n, STR):
        # 传感器窗口
        xw = np.stack([data[s][t-W+1:t+1] for s in SENSORS], axis=0)  # (N_S, W)
        # 工况均值
        wm = np.array([data[c][t-W+1:t+1].mean() for c in CONDS])
        # 瞬态检测：PLA变化率 > 阈值
        pla_diff = abs(data["PLA"][t] - data["PLA"][t-W+1])
        transient = pla_diff > 5.0  # PLA变化>5度为瞬态
        
        windows_X.append(xw)
        windows_W.append(wm)
        is_transient.append(transient)
    
    return np.array(windows_X), np.array(windows_W), np.array(is_transient)

log("=== E5: Transient Robustness Experiment ===")

# 加载数据
log("Loading GT-SysID data...")
train_files = sorted([f for f in os.listdir(GT_DIR) if f.startswith("FC_") and not f.startswith("FC_lin") and not f.startswith("FC_sweep") and not f.startswith("FC_test") and f.endswith(".mat")])
sweep_files = sorted([f for f in os.listdir(GT_DIR) if f.startswith("FC_sweep") and f.endswith(".mat")])
long_files = sorted([f for f in os.listdir(GT_DIR) if f.startswith("687") and f.endswith(".mat")])

log(f"  Train files (FC): {len(train_files)}")
log(f"  Sweep files (transient): {len(sweep_files)}")
log(f"  Long transient files: {len(long_files)}")

# 训练数据（FC文件，稳态）
all_X = []; all_W = []; all_trans = []
for fn in train_files:
    data = load_mat(os.path.join(GT_DIR, fn))
    X, Wm, trans = make_windows(data, W, STR)
    if X is not None:
        all_X.append(X); all_W.append(Wm); all_trans.append(trans)

train_X = np.concatenate(all_X, axis=0)
train_W = np.concatenate(all_W, axis=0)
train_trans = np.concatenate(all_trans, axis=0)

# 只用稳态段训练
steady_mask = ~train_trans
train_X_steady = train_X[steady_mask]
train_W_steady = train_W[steady_mask]

# Fallback: 如果无稳态窗口，用全部窗口训练
if train_X_steady.shape[0] == 0:
    log(f"  WARNING: No steady windows (PLA diff all >5), using all {len(train_X)} windows for training")
    train_X_steady = train_X
    train_W_steady = train_W

log(f"  Total windows: {len(train_X)}, steady: {train_X_steady.shape[0]}, transient: {train_trans.sum()}")

# 归一化
mx = train_X_steady.mean(axis=(0,2))  # (N_S,)
sx = train_X_steady.std(axis=(0,2)) + 1e-6
mw = train_W_steady.mean(axis=0)  # (N_W,)
sw = train_W_steady.std(axis=0) + 1e-6

# 转tensor
train_tensors = [
    (torch.tensor((train_X_steady[i] - mx[:, None]) / sx[:, None], dtype=torch.float32),
     torch.tensor((train_W_steady[i] - mw) / sw, dtype=torch.float32))
    for i in range(len(train_X_steady))
]
# 验证集（20%）
n_val = min(max(1, len(train_tensors) // 5), max(0, len(train_tensors) - 1))
val_tensors = train_tensors[:n_val]
train_tensors = train_tensors[n_val:]
log(f"  Train: {len(train_tensors)}, Val: {len(val_tensors)}")

# 测试数据（sweep文件，瞬态）
test_data = {}
for fn in sweep_files[:3]:  # 用前3个sweep文件测试
    data = load_mat(os.path.join(GT_DIR, fn))
    X, Wm, trans = make_windows(data, W, STR)
    if X is not None:
        test_data[fn] = {"X": X, "W": Wm, "trans": trans, "data": data}
        log(f"  Test {fn}: {len(X)} windows, {trans.sum()} transient")

# 模型
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

torch.manual_seed(args.seed); np.random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

# 测试encode维度
ctx0 = train_tensors[0][0].cuda()
gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"  encode: N_S={N_S_actual}, D_M={D_M}")

head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# 训练
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h, conds)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(dim=1).mean()
            loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
    sch.step()
    torch.cuda.empty_cache()
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测
pipe.model.eval(); head.eval()

# 验证集阈值
val_sq_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, _, _ = head(h, conds)
        val_sq_list.append(((ctxs - xh)**2).cpu().numpy())
val_sq = np.concatenate(val_sq_list)
val_scores = val_sq.mean(axis=2).max(axis=1)
thr_p99 = np.percentile(val_scores, 99)
thr_p95 = np.percentile(val_scores, 95)

# 测试集评估
results = {}
for fn, td in test_data.items():
    X, Wm, trans = td["X"], td["W"], td["trans"]
    scores_list = []
    for bi in range(0, len(X), 32):
        batch_X = X[bi:bi+32]
        batch_W = Wm[bi:bi+32]
        B = len(batch_X)
        ctxs = torch.stack([torch.tensor((batch_X[i] - mx[:, None]) / sx[:, None], dtype=torch.float32) for i in range(B)]).cuda()
        conds = torch.stack([torch.tensor((batch_W[i] - mw) / sw, dtype=torch.float32) for i in range(B)]).cuda()
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sq = ((ctxs - xh)**2).cpu().numpy()
            scores_list.append(sq.mean(axis=2).max(axis=1))
    scores = np.concatenate(scores_list)
    
    # 稳态vs瞬态误报率
    steady_mask = ~trans
    transient_mask = trans
    
    fpr_steady_p99 = np.mean(scores[steady_mask] > thr_p99) if steady_mask.sum() > 0 else 0
    fpr_trans_p99 = np.mean(scores[transient_mask] > thr_p99) if transient_mask.sum() > 0 else 0
    fpr_steady_p95 = np.mean(scores[steady_mask] > thr_p95) if steady_mask.sum() > 0 else 0
    fpr_trans_p95 = np.mean(scores[transient_mask] > thr_p95) if transient_mask.sum() > 0 else 0
    
    results[fn] = {
        "n_windows": len(scores),
        "n_steady": int(steady_mask.sum()),
        "n_transient": int(transient_mask.sum()),
        "fpr_steady_p99": round(float(fpr_steady_p99), 4),
        "fpr_transient_p99": round(float(fpr_trans_p99), 4),
        "fpr_steady_p95": round(float(fpr_steady_p95), 4),
        "fpr_transient_p95": round(float(fpr_trans_p95), 4),
    }
    log(f"  {fn}: steady FPR={fpr_steady_p99:.3f} transient FPR={fpr_trans_p99:.3f} (P99)")

# 绘图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(len(test_data), 1, figsize=(14, 4*len(test_data)), squeeze=False)
for i, (fn, td) in enumerate(test_data.items()):
    ax = axes[i, 0]
    # 重新计算scores用于绘图（简化：用已有结果）
    # 画PLA和误报时间线
    data = td["data"]
    n = len(data["PLA"])
    # 降采样PLA用于绘图
    plot_n = min(2000, n)
    plot_idx = np.linspace(0, n-1, plot_n).astype(int)
    ax2 = ax.twinx()
    ax2.plot(data["PLA"][plot_idx], color="gray", alpha=0.3, linewidth=0.5)
    ax2.set_ylabel("PLA", color="gray")
    
    # 误报标记（简化）
    res = results[fn]
    ax.set_title(f"{fn}: steady FPR={res['fpr_steady_p99']:.3f} transient FPR={res['fpr_transient_p99']:.3f}")
    ax.set_xlabel("Time (downsampled)")
    ax.set_ylabel("Anomaly Score")

fig.suptitle("E5: Transient vs Steady-State False Alarm Rate (GT-SysID, C0+FiLM)", fontsize=13)
plt.tight_layout()
fp = os.path.join(OUT_DIR, "e5_transient_fpr.png")
plt.savefig(fp, dpi=300, bbox_inches="tight")
plt.close()
log(f"saved: {fp}")

# 保存结果
result = {
    "experiment": "E5_transient",
    "data": "GT-SysID",
    "train_files": train_files,
    "test_files": list(test_data.keys()),
    "thresholds": {"P99": float(thr_p99), "P95": float(thr_p95)},
    "results": results,
    "config": {"W": W, "EP": EP, "N_S": N_S, "N_W": N_W, "downsample": 67},
    "time_sec": round(time.time() - t0, 1),
}
out_json = os.path.join(OUT_DIR, "e5_transient_results.json")
with open(out_json, "w") as f:
    json.dump(result, f, indent=2, default=str)
log(f"\nSaved: {out_json}")
log("Done.")
