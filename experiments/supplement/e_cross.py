# -*- coding: utf-8 -*-
"""统一跨数据集检测实验（E-CROSS）。
同一方法（Chronos-FRD C0协议）、同一评测（max_P99+PR-AUC+AUC）、同一报告格式。
支持多数据集适配器，确保跨数据集可比性。

用法: python e_cross.py --dataset petrobras --gpu 0 --seed 42
      python e_cross.py --dataset phm2024 --gpu 1 --seed 42
      python e_cross.py --dataset hai --gpu 2 --seed 42
      python e_cross.py --dataset xjtu --gpu 3 --seed 42
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True,
                    choices=["petrobras", "phm2024", "hai", "xjtu", "uci525"])
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT_DIR = "/root/autodl-tmp/logs_results"
os.makedirs(OUT_DIR, exist_ok=True)

# 统一配置
W=60; STR=60; EP=300; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

# ============================================================
# 数据集适配器
# ============================================================

def load_petrobras():
    """Petrobras真实燃机：79测点，选Top-14高方差传感器（匹配N-CMAPSS）。"""
    fp = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"
    df = pd.read_csv(fp)
    
    # 传感器列（排除role和offset_seconds）
    sensor_cols = [c for c in df.columns if c not in ["role", "offset_seconds"]]
    
    # 按方差选Top-14（高方差=信息量大）
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-14:]  # Top-14
    top_cols = [sensor_cols[i] for i in sorted(top_idx)]
    
    sensors = [f"S{i}" for i in range(len(top_cols))]
    X = df[top_cols].values.astype(np.float32)  # (23311, 14)
    X = np.nan_to_num(X)
    print(f"  Selected {len(top_cols)} sensors (top variance from {len(sensor_cols)} total)")
    
    # 标签：normal=0, test-0=1(早期异常), test-1=1(晚期异常)
    roles = df["role"].values
    labels = (roles != "normal").astype(int)
    
    # 无工况变量（Petrobras无显式工况）
    conds = np.zeros((len(X), 1), dtype=np.float32)
    n_cond = 1
    use_film = False
    
    return X, labels, conds, n_cond, use_film, "Petrobras真实燃机(Top-14)", sensors

def load_phm2024():
    """PHM2024多机型：7传感器，官方标签。"""
    train_fp = "/root/autodl-tmp/data/PHM/training_data.csv"
    X_train = pd.read_csv(train_fp)
    
    # PHM2024格式：每行是一个飞行循环快照
    # 列包括传感器+条件+标签
    cols = list(X_train.columns)
    print(f"  PHM2024 columns: {cols}")
    
    # 自动识别传感器列（数值列，排除ID/标签/时间）
    exclude = ["id", "label", "time", "cycle", "flight", "class", "y"]
    sensor_cols = [c for c in cols if c.lower() not in exclude and X_train[c].dtype in ["float64", "int64", "float32"]]
    cond_cols = [c for c in sensor_cols if any(k in c.lower() for k in ["alt", "mach", "tra", "t2", "xm", "condition"])]
    sensor_cols = [c for c in sensor_cols if c not in cond_cols]
    
    X = X_train[sensor_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    
    # 标签
    if "label" in cols:
        labels = X_train["label"].values.astype(int)
    elif "class" in cols:
        labels = (X_train["class"] > 0).astype(int)
    else:
        # 无显式标签，用后30%作为异常
        n = len(X)
        labels = np.zeros(n, dtype=int)
        labels[int(n*0.7):] = 1
    
    # 工况
    if cond_cols:
        conds = X_train[cond_cols].values.astype(np.float32)
        n_cond = len(cond_cols)
        use_film = True
    else:
        conds = np.zeros((len(X), 1), dtype=np.float32)
        n_cond = 1
        use_film = False
    
    return X, labels, conds, n_cond, use_film, "PHM2024多机型", [f"S{i}" for i in range(len(sensor_cols))]

def load_hai():
    """HAI ICS攻击：选Top-14高方差变量（防止OOM）。"""
    import gzip
    
    # 使用hai-20.07
    hai_dir = "/root/autodl-tmp/data/HAI_LogHub/hai-20.07"
    gz_files = sorted(glob.glob(f"{hai_dir}/*.gz"))
    
    if not gz_files:
        # 尝试其他路径
        hai_dir = "/root/autodl-tmp/data/HAI_LogHub"
        gz_files = sorted(glob.glob(f"{hai_dir}/**/*.gz", recursive=True))
    
    if not gz_files:
        raise FileNotFoundError(f"No HAI data found in {hai_dir}")
    
    dfs = []
    for fp in gz_files[:2]:  # 用前2个文件
        with gzip.open(fp, "rt") as f:
            dfs.append(pd.read_csv(f))
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"  HAI shape: {df.shape}")
    
    # HAI格式：时间戳 + 传感器 + 攻击标签
    exclude = ["time", "timestamp", "date", "label", "attack", "P1", "P2"]
    sensor_cols = [c for c in df.columns if c.lower() not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
    
    # 按方差选Top-14
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-14:]
    top_cols = [sensor_cols[i] for i in sorted(top_idx)]
    
    X = df[top_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    print(f"  Selected {len(top_cols)} from {len(sensor_cols)} variables")
    
    # 标签
    label_col = None
    for c in df.columns:
        if "attack" in c.lower() or "label" in c.lower():
            label_col = c; break
    
    if label_col:
        labels = (df[label_col] > 0).astype(int)
    else:
        n = len(X)
        labels = np.zeros(n, dtype=int)
        labels[int(n*0.7):] = 1
    
    conds = np.zeros((len(X), 1), dtype=np.float32)
    n_cond = 1
    use_film = False
    
    return X, labels, conds, n_cond, use_film, "HAI ICS攻击", [f"S{i}" for i in range(len(sensor_cols))]

def load_xjtu():
    """XJTU-SY轴承：2通道振动，降采样到1Hz。"""
    xjtu_dir = "/root/autodl-tmp/data/XJTU-SY"
    
    # 找一个工况目录
    cond_dirs = glob.glob(f"{xjtu_dir}/*")
    if not cond_dirs:
        raise FileNotFoundError(f"No XJTU-SY data at {xjtu_dir}")
    
    # 用第一个工况的第一个轴承
    bearing_dir = cond_dirs[0]
    csv_files = sorted(glob.glob(f"{bearing_dir}/*.csv"))[:500]  # 限制文件数
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV in {bearing_dir}")
    
    all_data = []
    for fp in csv_files:
        df = pd.read_csv(fp)
        # XJTU-SY: 2通道（水平/垂直振动）+ 时间
        cols = [c for c in df.columns if "vibr" in c.lower() or c in ["0", "1", "Horizontal", "Vertical"]]
        if len(cols) < 2:
            cols = list(df.columns[:2])
        
        data = df[cols].values.astype(np.float32)
        # 降采样到1Hz（原始25.6kHz，取每25600个点的均值）
        n_orig = len(data)
        n_ds = n_orig // 25600
        if n_ds > 0:
            data_ds = np.array([data[i*25600:(i+1)*25600].mean(axis=0) for i in range(n_ds)])
        else:
            data_ds = data[::1000]  # 备选降采样
        
        all_data.append(data_ds)
    
    X = np.concatenate(all_data, axis=0)
    X = np.nan_to_num(X)
    
    # 标签：后半段为退化（轴承全寿命退化）
    n = len(X)
    labels = np.zeros(n, dtype=int)
    labels[int(n*0.6):] = 1  # 后40%为退化
    
    # 工况：转速/载荷（从目录名提取）
    conds = np.zeros((n, 1), dtype=np.float32)
    n_cond = 1
    use_film = False
    
    return X, labels, conds, n_cond, use_film, "XJTU-SY轴承振动", ["Horizontal", "Vertical"]

def load_uci525():
    """UCI525真实燃机电厂：11变量，5年小时级。"""
    uci_dir = "/root/autodl-tmp/data/real/UCI525"
    csv_files = sorted(glob.glob(f"{uci_dir}/gt_*.csv"))
    
    dfs = [pd.read_csv(fp) for fp in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    
    # 传感器列
    sensor_cols = [c for c in df.columns if c not in ["AT", "AP", "AH"]]  # 排除环境量
    cond_cols = ["AT", "AP", "AH"]  # 环境作为工况
    
    X = df[sensor_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    
    conds = df[cond_cols].values.astype(np.float32)
    
    # 标签：CO/NOX排放异常或TEY功率偏离
    # 用后20%作为"异常"（性能退化）
    n = len(X)
    labels = np.zeros(n, dtype=int)
    labels[int(n*0.8):] = 1
    
    return X, labels, conds, len(cond_cols), True, "UCI525真实电厂", sensor_cols

DATASET_LOADERS = {
    "petrobras": load_petrobras,
    "phm2024": load_phm2024,
    "hai": load_hai,
    "xjtu": load_xjtu,
    "uci525": load_uci525,
}

# ============================================================
# 统一训练+评测
# ============================================================

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, use_film=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.use_film = use_film
        if use_film:
            self.film = nn.Linear(cond_dim, lat * 2)
    def forward(self, h, cond=None):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        if self.use_film and cond is not None:
            g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

def make_windows(X, labels, conds, W, STR):
    """统一的窗口创建。X:(n, n_feat) → windows:(n_win, n_feat, W)。"""
    n, n_feat = X.shape
    if n < W * 2:
        return None, None, None
    
    windows = []; win_labels = []; win_conds = []
    for t in range(W-1, n, STR):
        xw = X[t-W+1:t+1].T  # (n_feat, W)
        yw = 1 if labels[t-W+1:t+1].sum() > W//2 else 0
        wm = conds[t-W+1:t+1].mean(axis=0) if conds is not None else np.zeros(1)
        windows.append(xw); win_labels.append(yw); win_conds.append(wm)
    
    return np.array(windows), np.array(win_labels), np.array(win_conds)

def run_experiment(dataset_name, seed=42):
    """统一实验流程。"""
    log(f"\n{'='*60}")
    log(f"E-CROSS: {dataset_name} (seed={seed})")
    log(f"{'='*60}")
    
    # 1. 加载数据
    log("Loading data...")
    X, labels, conds, n_cond, use_film, ds_name, sensors = DATASET_LOADERS[dataset_name]()
    n_feat = len(sensors)
    log(f"  Dataset: {ds_name}")
    log(f"  Shape: X={X.shape}, labels={labels.shape}, n_feat={n_feat}")
    log(f"  Anomaly ratio: {labels.mean():.2%}")
    log(f"  Conditions: {n_cond} vars, FiLM={'ON' if use_film else 'OFF'}")
    
    # 2. 窗口化
    windows, win_labels, win_conds = make_windows(X, labels, conds, W, STR)
    if windows is None:
        log("  SKIP: data too short")
        return None
    
    n_windows = len(windows)
    n_normal = int((win_labels == 0).sum())
    n_anomaly = int((win_labels == 1).sum())
    log(f"  Windows: {n_windows} (normal={n_normal}, anomaly={n_anomaly})")
    
    if n_normal < 10 or n_anomaly < 5:
        log("  SKIP: insufficient windows")
        return None
    
    # 3. 分割
    normal_idx = np.where(win_labels == 0)[0]
    n_train = max(5, n_normal // 2)
    n_val = max(3, n_normal // 4)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train+n_val]
    test_idx = np.arange(n_windows)  # 全部测试
    
    # 4. 归一化
    train_data = windows[train_idx]
    mx = train_data.mean(axis=(0, 2))
    sx = train_data.std(axis=(0, 2)) + 1e-6
    mw = win_conds[train_idx].mean(axis=0) if n_cond > 0 else np.zeros(1)
    sw = win_conds[train_idx].std(axis=0) + 1e-6 if n_cond > 0 else np.ones(1)
    
    def norm_x(xw):
        return ((xw - mx[:, None]) / sx[:, None])
    def norm_w(wm):
        return (wm - mw) / sw if n_cond > 0 else np.zeros(1)
    
    train_tensors = [(torch.tensor(norm_x(windows[i]), dtype=torch.float32),
                      torch.tensor(norm_w(win_conds[i]), dtype=torch.float32)) for i in train_idx]
    val_tensors = [(torch.tensor(norm_x(windows[i]), dtype=torch.float32),
                    torch.tensor(norm_w(win_conds[i]), dtype=torch.float32)) for i in val_idx]
    
    N_S = n_feat
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 5. 模型
    log("Loading Chronos-2...")
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    
    ctx0 = train_tensors[0][0].cuda()
    gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S_actual, _, D_M = h0.shape
    log(f"  encode: N_S={N_S_actual}, D_M={D_M}")
    
    head = UnifiedHead(N_S_actual, D_M, W, LATENT, n_cond, use_film=use_film).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    
    # 6. 训练
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds_batch = torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            context = ctxs.reshape(B * N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, mu, lv = head(h, conds_batch)
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(dim=1).mean()
                loss = r + BETA * kl
                if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()):
                    opt.zero_grad(); continue
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
                opt.step()
        sch.step()
        torch.cuda.empty_cache()
        if (ep+1) % 50 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 7. 评测
    pipe.model.eval(); head.eval()
    log("Evaluating...")
    
    # 验证集阈值
    val_scores = []
    with torch.no_grad():
        for i in val_idx:
            x = torch.tensor(norm_x(windows[i]), dtype=torch.float32).cuda()
            c = torch.tensor(norm_w(win_conds[i]), dtype=torch.float32).unsqueeze(0).cuda() if use_film else None
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h, c)
            val_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
    val_scores = np.nan_to_num(np.array(val_scores), nan=0.0)
    thr_p99 = np.percentile(val_scores, 99)
    
    # 测试集
    test_scores = []
    for i in test_idx:
        x = torch.tensor(norm_x(windows[i]), dtype=torch.float32).unsqueeze(0).cuda()
        c = torch.tensor(norm_w(win_conds[i]), dtype=torch.float32).unsqueeze(0).cuda() if use_film else None
        with torch.no_grad():
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h, c)
            test_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
    test_scores = np.nan_to_num(np.array(test_scores), nan=0.0)
    y = win_labels[test_idx].astype(int)
    
    del pipe, head; torch.cuda.empty_cache()
    
    # 8. 指标
    pr_auc = average_precision_score(y, test_scores) if len(np.unique(y)) > 1 else 0
    auc_roc = roc_auc_score(y, test_scores) if len(np.unique(y)) > 1 else 0.5
    pred = (test_scores > thr_p99).astype(int)
    f1 = f1_score(y, pred, zero_division=0)
    fpr = np.mean(test_scores[y == 0] > thr_p99) if (y == 0).sum() > 0 else 0
    
    # AUC late（后半段异常）
    anomaly_idx = np.where(y == 1)[0]
    if len(anomaly_idx) > 0:
        late_start = anomaly_idx[len(anomaly_idx) // 2]
        late_mask = np.zeros(len(y), dtype=bool)
        late_mask[late_start:] = True
        late_mask = late_mask | (y == 0)
        auc_late = roc_auc_score(y[late_mask], test_scores[late_mask]) if len(np.unique(y[late_mask])) > 1 else 0.5
    else:
        auc_late = 0.5
    
    result = {
        "dataset": dataset_name, "ds_name": ds_name, "seed": seed,
        "n_feat": n_feat, "n_windows": n_windows, "n_normal": n_normal, "n_anomaly": n_anomaly,
        "use_film": use_film, "n_cond": n_cond,
        "auc_late": round(float(auc_late), 4), "auc_full": round(float(auc_roc), 4),
        "f1_p99": round(float(f1), 4), "pr_auc": round(float(pr_auc), 4),
        "fpr": round(float(fpr), 4),
        "composite_5": round(float((auc_late + auc_roc + f1 + (1-fpr) + (1-np.mean(pred!=y if len(y)>0 else 0)))/5), 4),
        "time_sec": round(time.time() - t0, 1),
    }
    
    log(f"\n=== Result: {ds_name} ===")
    log(f"  AUC(late)={auc_late:.4f} AUC(full)={auc_roc:.4f} F1={f1:.4f} PR-AUC={pr_auc:.4f} FPR={fpr:.4f}")
    log(f"  Time: {time.time()-t0:.0f}s")
    
    out_fp = os.path.join(OUT_DIR, f"e_cross_{dataset_name}_seed{seed}.json")
    with open(out_fp, "w") as f:
        json.dump(result, f, indent=2, default=str)
    log(f"Saved: {out_fp}")
    
    return result

# === 主流程 ===
log(f"=== E-CROSS: Unified Cross-Dataset Detection ===")
log(f"Dataset: {args.dataset}, GPU: {args.gpu}, Seed: {args.seed}")
log(f"Protocol: C0 (EP={EP}, W={W}, MAE, max_P99)")
log(f"Metrics: AUC(late) + AUC(full) + F1 + PR-AUC + FPR")

result = run_experiment(args.dataset, args.seed)
if result:
    log(f"\n{'='*60}")
    log(f"CROSS-DATASET RESULT:")
    log(f"  {result['ds_name']}: AUC_l={result['auc_late']} AUC_f={result['auc_full']} "
        f"F1={result['f1_p99']} PR-AUC={result['pr_auc']} FPR={result['fpr']}")
    log(f"{'='*60}")
log("Done.")
