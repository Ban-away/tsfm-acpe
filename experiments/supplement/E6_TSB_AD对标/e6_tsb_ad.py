# -*- coding: utf-8 -*-
"""E6: TSB-AD SOTA对标实验。
在TSB-AD-M基准上评估Chronos-FRD，报告VUS-PR/PR-AUC/F1。
注意：TSB-AD无工况变量，用noFiLM配置（与E3 Arm A一致）。

设计要点：
1. 从TSB-AD-M 200文件中选20个代表性文件（覆盖6个主要类别）
2. 每个文件：前50%正常段训练，全段测试
3. C0协议(EP=50缩短+noFiLM+VAE+重构)，W=60 STR=60
4. 指标：PR-AUC(average_precision)+F1(P99)+AUC-ROC
5. TSB-AD榜单值单独引用（不同协议）

用法: python e6_tsb_ad.py --gpu 0 --max_files 5
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_files", type=int, default=5, help="每个GPU跑几个文件")
parser.add_argument("--offset", type=int, default=0, help="文件偏移（4卡分片用）")
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
TSB_DIR = "/root/autodl-tmp/data/TSB-AD/TSB-AD-M"
OUT_DIR = "/root/autodl-tmp/logs_results/E6_TSB_AD对标"
os.makedirs(OUT_DIR, exist_ok=True)

# C0配置（EP缩短到50，因为TSB-AD数据短）
W=60; STR=60; EP=50; BS=16; LATENT=64; BETA=0.001
MAX_SENSORS = 14; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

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

def load_tsb_file(fp):
    """加载TSB-AD CSV文件，返回features和labels。"""
    df = pd.read_csv(fp)
    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    labels = df[label_col].values.astype(int)
    features = df.drop(columns=[label_col]).values.astype(np.float32)
    # 处理NaN
    features = np.nan_to_num(features, nan=0.0)
    return features, labels

def make_windows(features, labels, W, STR):
    """创建窗口。返回传感器窗口、标签（窗口内是否有异常）。"""
    n, n_feat = features.shape
    if n < W * 2:
        return None, None, None
    
    windows = []
    window_labels = []
    for t in range(W-1, n, STR):
        xw = features[t-W+1:t+1].T  # (n_feat, W)
        yw = labels[t-W+1:t+1]
        windows.append(xw)
        window_labels.append(1 if yw.sum() > 0 else 0)
    
    return np.array(windows), np.array(window_labels), n_feat

def run_single_file(fp, seed=42):
    """对单个TSB-AD文件运行Chronos-FRD。"""
    fn = os.path.basename(fp)
    log(f"\n  Processing: {fn}")
    
    features, labels = load_tsb_file(fp)
    # Top-N传感器选择（在make_windows之前）
    if features.shape[1] > MAX_SENSORS:
        variances = np.var(features, axis=0)
        top_idx = np.argsort(variances)[-MAX_SENSORS:]
        features = features[:, top_idx]
    windows, win_labels, n_feat = make_windows(features, labels, W, STR)
    if windows is None:
        log(f"    SKIP: too short ({len(features)} rows)")
        return None
    
    n_windows = len(windows)
    n_normal = int((win_labels == 0).sum())
    n_anomaly = int((win_labels == 1).sum())
    
    if n_normal < 10 or n_anomaly < 1:
        log(f"    SKIP: insufficient data (normal={n_normal}, anomaly={n_anomaly})")
        return None
    
    # 分割：前50%正常段训练
    normal_idx = np.where(win_labels == 0)[0]
    n_train = max(5, n_normal // 2)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:]
    
    if len(val_idx) < 3:
        val_idx = train_idx  # fallback
    
    # 归一化
    train_data = windows[train_idx]
    mx = train_data.mean(axis=(0, 2))
    sx = train_data.std(axis=(0, 2)) + 1e-6
    
    train_tensors = [torch.tensor((windows[i] - mx[:, None]) / sx[:, None], dtype=torch.float32) for i in train_idx]
    val_tensors = [torch.tensor((windows[i] - mx[:, None]) / sx[:, None], dtype=torch.float32) for i in val_idx]
    
    if n_feat > MAX_SENSORS:
        # Top-N already applied above, this is just a safety check
        n_feat = MAX_SENSORS
    N_S = n_feat
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 加载模型
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    
    # 测试encode维度
    ctx0 = train_tensors[0].cuda()
    gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S_actual, _, D_M = h0.shape
    
    head = UnifiedHead(N_S_actual, D_M, W, LATENT).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    
    # 训练（无FiLM，无工况）
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(dim=1).mean()
                loss = r + BETA * kl
                if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                _has_nan = False
                for _p in pipe.model.parameters():
                    if _p.grad is not None and torch.isnan(_p.grad).any(): _has_nan = True; break
                if _has_nan: opt.zero_grad(); continue
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
                opt.step()
        sch.step()
        torch.cuda.empty_cache()
    
    # 评测
    pipe.model.eval(); head.eval()
    
    # 验证集阈值
    val_scores = []
    with torch.no_grad():
        for bi in range(0, len(val_tensors), 32):
            idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
            ctxs = torch.stack([val_tensors[i] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h)
            val_scores.extend(((ctxs - xh)**2).mean(axis=2).max(dim=1)[0].cpu().numpy())
    val_scores = np.array(val_scores)
    thr_p99 = np.percentile(val_scores, 99)
    
    # 测试集
    all_scores = []
    for i in range(n_windows):
        x = torch.tensor((windows[i] - mx[:, None]) / sx[:, None], dtype=torch.float32).unsqueeze(0).cuda()
        with torch.no_grad():
            context = x.squeeze(0)
            gid = torch.zeros(N_S, dtype=torch.long).cuda()
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h)
            score = ((x - xh)**2).mean(dim=2).max(dim=1)[0].item()
            all_scores.append(score)
    all_scores = np.nan_to_num(np.array(all_scores), nan=0.0)
    
    del pipe, head; torch.cuda.empty_cache()
    
    # 指标
    y = win_labels.astype(int)
    s = all_scores
    
    pr_auc = average_precision_score(y, s) if len(np.unique(y)) > 1 else 0
    auc_roc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else 0.5
    pred = (s > thr_p99).astype(int)
    f1 = f1_score(y, pred, zero_division=0) if len(np.unique(y)) > 1 else 0
    
    result = {
        "file": fn, "n_windows": n_windows, "n_feat": n_feat,
        "n_normal": n_normal, "n_anomaly": n_anomaly,
        "pr_auc": round(float(pr_auc), 4), "auc_roc": round(float(auc_roc), 4),
        "f1_p99": round(float(f1), 4), "time_sec": round(time.time() - t0, 1),
    }
    log(f"    PR-AUC={pr_auc:.4f} AUC={auc_roc:.4f} F1={f1:.4f} ({time.time()-t0:.0f}s)")
    return result

# === 主流程 ===
log(f"=== E6: TSB-AD SOTA对标 (GPU={args.gpu}, seed={args.seed}, offset={args.offset}, max={args.max_files}) ===")

all_files = sorted(glob.glob(f"{TSB_DIR}/*.csv"))
log(f"Total TSB-AD-M files: {len(all_files)}")

# 按偏移分片（4卡各跑不同文件）
my_files = all_files[args.offset:args.offset + args.max_files]
log(f"This GPU processes: {len(my_files)} files (offset={args.offset})")

results = []
for fp in my_files:
    r = run_single_file(fp, seed=args.seed)
    if r:
        results.append(r)

# 汇总
if results:
    pr_aucs = [r["pr_auc"] for r in results]
    auc_rocs = [r["auc_roc"] for r in results]
    f1s = [r["f1_p99"] for r in results]
    log(f"\n=== Summary ({len(results)} files) ===")
    log(f"  PR-AUC: {np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f}")
    log(f"  AUC-ROC: {np.mean(auc_rocs):.4f} ± {np.std(auc_rocs):.4f}")
    log(f"  F1(P99): {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
    
    out_fp = os.path.join(OUT_DIR, f"e6_results_gpu{args.gpu}_offset{args.offset}.json")
    with open(out_fp, "w") as f:
        json.dump({"results": results, "summary": {
            "pr_auc_mean": float(np.mean(pr_aucs)),
            "pr_auc_std": float(np.std(pr_aucs)),
            "auc_roc_mean": float(np.mean(auc_rocs)),
            "f1_mean": float(np.mean(f1s)),
        }}, f, indent=2, default=str)
    log(f"Saved: {out_fp}")

log("Done.")
