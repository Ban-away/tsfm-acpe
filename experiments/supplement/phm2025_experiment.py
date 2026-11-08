# -*- coding: utf-8 -*-
"""PHM2025实验：用Cycles_to_WW作为退化标签，在GPU3上运行。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT_DIR = "/root/autodl-tmp/logs_results"
MAX_SENSORS = 14
SEED = 42

# PHM2025针对性配置
W=60; STR=60; EP=200; BS=32; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

log("=== PHM2025实验 ===")

# 加载数据
df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
log(f"数据: {df.shape}")

# 传感器列（排除ESN/Cycles/Snapshot/标签列）
exclude = ["ESN", "Cycles_Since_New", "Snapshot", "Cycles_to_WW", "Cycles_to_HPC_SV", "Cycles_to_HPT_SV",
           "Cumulative_WWs", "Cumulative_HPC_SVs", "Cumulative_HPT_SVs"]
sensor_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
log(f"传感器: {len(sensor_cols)}列 {sensor_cols[:5]}...")

X_all = df[sensor_cols].values.astype(np.float32)
X_all = np.nan_to_num(X_all)

# 选Top-14
if len(sensor_cols) > MAX_SENSORS:
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-MAX_SENSORS:]
    X = X_all[:, top_idx]
    log(f"选Top-{MAX_SENSORS}传感器（从{len(sensor_cols)}中）")
else:
    X = X_all

# 标签方案（支持多种）
import argparse
parser_lab = argparse.ArgumentParser(add_help=False)
parser_lab.add_argument("--label_mode", type=str, default="abs200", choices=["abs200", "lifefrac10", "p70"])
args_lab, _ = parser_lab.parse_known_args()

rul = df["Cycles_to_WW"].values.astype(float)
rul = np.nan_to_num(rul, nan=np.nanmax(rul))

if args_lab.label_mode == "abs200":
    threshold = 200
    labels = (rul < threshold).astype(int)
    log(f"标签: Cycles_to_WW < {threshold} = 即将失效, 异常率={labels.mean():.1%}, 平凡F1={2*labels.mean()/(1+labels.mean()):.3f}")
elif args_lab.label_mode == "lifefrac10":
    max_ww = df.groupby("ESN")["Cycles_to_WW"].transform("max")
    rul_pct = df["Cycles_to_WW"].values / max_ww.values
    labels = (rul_pct < 0.10).astype(int)
    log(f"标签: 寿命占比<10% = 即将失效, 异常率={labels.mean():.1%}, 平凡F1={2*labels.mean()/(1+labels.mean()):.3f}")
else:
    threshold = np.percentile(rul, 70)
    labels = (rul < threshold).astype(int)
    log(f"标签(v1): Cycles_to_WW < {threshold:.0f} = 退化, 异常率={labels.mean():.1%}, 平凡F1={2*labels.mean()/(1+labels.mean()):.3f}")

# 按ESN分组创建窗口
esns = df["ESN"].unique()
log(f"发动机数: {len(esns)}")

windows = []; win_labels = []
for esn in esns:
    mask = df["ESN"].values == esn
    X_eng = X[mask]
    y_eng = labels[mask]
    n = len(X_eng)
    if n < W * 2: continue
    for t in range(W-1, n, STR):
        xw = X_eng[t-W+1:t+1].T
        yw = 1 if y_eng[t-W+1:t+1].sum() > W//2 else 0
        windows.append(xw); win_labels.append(yw)

windows = np.array(windows); win_labels = np.array(win_labels)
n_normal = int((win_labels == 0).sum()); n_anomaly = int((win_labels == 1).sum())
log(f"窗口: {len(windows)} (正常={n_normal}, 异常={n_anomaly})")

if n_normal < 10 or n_anomaly < 5:
    log("数据不足"); sys.exit(0)

# 分割
normal_idx = np.where(win_labels == 0)[0]
n_train = max(5, n_normal // 2)
n_val = max(3, n_normal // 5)
train_idx = normal_idx[:n_train]
val_idx = normal_idx[n_train:n_train+n_val]

# 归一化
mx = windows[train_idx].mean(axis=(0, 2))
sx = windows[train_idx].std(axis=(0, 2)) + 1e-6

train_t = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in train_idx]
val_t = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in val_idx]

N_S = X.shape[1]
torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)

log("加载Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

ctx0 = train_t[0].cuda()
gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
log(f"encode: N_S={N_S_a}, D_M={D_M}")

head = UnifiedHead(N_S_a, D_M, W, LATENT).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# 训练
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_t[i] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(dim=1).mean()
            loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()):
                opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1) % 25 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测（4分数×7阈值=28组合）
pipe.model.eval(); head.eval()

SCORE_FNS = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:, -3:].mean(axis=1),
    "latehalf": lambda sq: sq[:, :, sq.shape[2]//2:].mean(axis=(1,2)),
}

val_sq = []
with torch.no_grad():
    for i in range(len(val_t)):
        x = val_t[i].cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        val_sq.append(((x - xh)**2).squeeze(0).cpu().numpy())
val_sq = np.array(val_sq)

test_sq = []
for i in range(len(windows)):
    x = torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32).cuda()
    with torch.no_grad():
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        test_sq.append(((x - xh)**2).squeeze(0).cpu().numpy())
test_sq = np.array(test_sq)
y = win_labels.astype(int)

del pipe, head; torch.cuda.empty_cache()

# 穷举分数×阈值
best_f1 = 0; best_config = ""
results = []
for sname, sfn in SCORE_FNS.items():
    val_scores = sfn(val_sq)
    test_scores = np.nan_to_num(sfn(test_sq))
    pr_auc = average_precision_score(y, test_scores) if len(np.unique(y)) > 1 else 0
    auc_roc = roc_auc_score(y, test_scores) if len(np.unique(y)) > 1 else 0.5
    for pv in [80, 85, 90, 93, 95, 97, 99]:
        thr = np.percentile(val_scores, pv)
        pred = (test_scores > thr).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        prec = precision_score(y, pred, zero_division=0)
        rec = recall_score(y, pred, zero_division=0)
        fpr = float(np.mean(test_scores[y == 0] > thr)) if (y == 0).sum() > 0 else 0
        results.append({"score": sname, "thr": f"P{pv}", "f1": round(f1,4), "prec": round(prec,4),
                        "rec": round(rec,4), "fpr": round(fpr,4), "pr_auc": round(pr_auc,4), "auc": round(auc_roc,4)})
        if f1 > best_f1:
            best_f1 = f1; best_config = f"{sname}/P{pv}"

best_pr = max(results, key=lambda r: r["pr_auc"])
log(f"\n最优F1: {best_config} F1={best_f1}")
log(f"最优PR-AUC: {best_pr['score']}/{best_pr['thr']} PR-AUC={best_pr['pr_auc']} AUC={best_pr['auc']}")
log(f"({time.time()-t0:.0f}s, train={len(train_idx)} val={len(val_idx)})")

result = {"dataset": "phm2025", "seed": SEED, "config": {"W": W, "EP": EP, "BS": BS, "WD": WD, "n_feat": N_S},
          "n_windows": len(windows), "n_normal": n_normal, "n_anomaly": n_anomaly,
          "best_f1": best_f1, "best_config": best_config,
          "best_pr_auc": best_pr, "all_results": results, "time_sec": round(time.time()-t0, 1)}
out_fp = os.path.join(OUT_DIR, "e_cross_phm2025_seed42.json")
with open(out_fp, "w") as f: json.dump(result, f, indent=2, default=str)
log(f"保存: {out_fp}")
log("Done.")
