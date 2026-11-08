# -*- coding: utf-8 -*-
"""E-CROSS v2：每数据集针对性配置 + 自动调参。
不再一棒子打死用C0，而是根据数据特性选择W/EP/BS/FiLM。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT_DIR = "/root/autodl-tmp/logs_results"
MAX_SENSORS = 14  # Chronos-2 group attention的内存限制

# === 每数据集针对性配置 ===
DATASET_CONFIGS = {
    "petrobras": {
        "W": 30, "STR": 30, "EP": 150, "BS": 16, "LATENT": 64, "BETA": 0.001,
        "WD": 0.01, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "真实燃机:58训练窗口→W=30增窗口,EP=150防过拟合,BS=16,WD=0.01加强正则"
    },
    "phm2024": {
        "W": 60, "STR": 60, "EP": 200, "BS": 32, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "多机型:348训练窗口,EP=200平衡,BS=32"
    },
    "uci525": {
        "W": 60, "STR": 60, "EP": 300, "BS": 64, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": True, "n_cond": 3,
        "desc": "真实电厂:244训练窗口+有工况(AT/AP/AH)→C0配置+FiLM"
    },
    "hai": {
        "W": 60, "STR": 60, "EP": 100, "BS": 32, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "ICS攻击:EP=100快速训练"
    },
    "skab": {
        "W": 30, "STR": 15, "EP": 100, "BS": 16, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "SKAB阀故障:小样本W=30 STR=15增窗口,BS=16"
    },
    "tep": {
        "W": 60, "STR": 60, "EP": 100, "BS": 32, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "TEP:21故障场景,EP=100快速训练"
    },
    "xjtu": {
        "W": 60, "STR": 60, "EP": 200, "BS": 32, "LATENT": 64, "BETA": 0.001,
        "WD": 0.001, "LR_ENC": 1e-3, "LR_HEAD": 5e-3, "GRAD_CLIP": 1.0, "LOSS": "mae",
        "use_film": False, "n_cond": 1,
        "desc": "轴承振动:降采样后EP=200"
    },
}

cfg = DATASET_CONFIGS[args.dataset]
W = cfg["W"]; STR = cfg["STR"]; EP = cfg["EP"]; BS = cfg["BS"]
LATENT = cfg["LATENT"]; BETA = cfg["BETA"]; WD = cfg["WD"]
LR_ENC = cfg["LR_ENC"]; LR_HEAD = cfg["LR_HEAD"]; GRAD_CLIP = cfg["GRAD_CLIP"]
LOSS_TYPE = cfg["LOSS"]; USE_FILM = cfg["use_film"]; N_COND = cfg["n_cond"]

log(f"=== E-CROSS: {args.dataset} ===")
log(f"配置: W={W} EP={EP} BS={BS} FiLM={USE_FILM} WD={WD}")
log(f"理由: {cfg['desc']}")

# === 数据加载（每数据集独立适配）===

def load_petrobras():
    fp = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"
    df = pd.read_csv(fp)
    sensor_cols = [c for c in df.columns if c not in ["role", "offset_seconds"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-MAX_SENSORS:]
    X = X_all[:, top_idx]
    labels = (df["role"].values != "normal").astype(int)
    conds = np.zeros((len(X), 1), dtype=np.float32)
    return X, labels, conds, f"Petrobras真实燃机(Top-{MAX_SENSORS})"

def load_phm2024():
    df = pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
    exclude = ["ESN", "Cycles_Since_New", "Snapshot", "label", "class", "id", "time"]
    sensor_cols = [c for c in df.columns if c.lower() not in [e.lower() for e in exclude] and df[c].dtype in ["float64", "int64", "float32"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    if len(sensor_cols) > MAX_SENSORS:
        variances = np.var(X_all, axis=0)
        top_idx = np.argsort(variances)[-MAX_SENSORS:]
        X = X_all[:, top_idx]
    else:
        X = X_all
    label_col = [c for c in df.columns if "label" in c.lower() or "class" in c.lower()]
    labels = (df[label_col[0]] > 0).astype(int) if label_col else np.array([1 if i > len(df)*0.7 else 0 for i in range(len(df))])
    conds = np.zeros((len(X), 1), dtype=np.float32)
    return X, labels, conds, f"PHM2024多机型({X.shape[1]}传感器)"

def load_uci525():
    csv_files = sorted(glob.glob("/root/autodl-tmp/data/real/UCI525/gt_*.csv"))
    dfs = [pd.read_csv(fp) for fp in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    cond_cols = ["AT", "AP", "AH"]
    sensor_cols = [c for c in df.columns if c not in cond_cols]
    X = df[sensor_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    conds = df[cond_cols].values.astype(np.float32)
    n = len(X)
    labels = np.zeros(n, dtype=int)
    labels[int(n*0.8):] = 1
    return X, labels, conds, f"UCI525真实电厂({len(sensor_cols)}传感器+3工况)"

def load_hai():
    # 优先读HAI 22.04 test文件（train文件Attack全为0，不能用于异常检测）
    test_files = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/test*.csv"))
    if test_files:
        dfs = [pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in test_files]
        df = pd.concat(dfs, ignore_index=True)
    else:
        # 回退到20.07/21.03 csv
        csv_files = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-20.07/*.csv"))
        if not csv_files:
            csv_files = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/**/*.csv", recursive=True))
        if not csv_files:
            import gzip
            gz_files = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/**/*.gz", recursive=True))
            dfs = [pd.read_csv(gzip.open(fp, "rt")) for fp in gz_files[:4]]
        else:
            dfs = []
            for fp in csv_files[:4]:
                sep = ';' if '20.07' in fp else ','
                dfs.append(pd.read_csv(fp, sep=sep))
        df = pd.concat(dfs, ignore_index=True)
    exclude = ["time", "timestamp", "date", "label", "attack", "P1", "P2"]
    sensor_cols = [c for c in df.columns if c.lower() not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    if len(sensor_cols) > MAX_SENSORS:
        variances = np.var(X_all, axis=0)
        top_idx = np.argsort(variances)[-MAX_SENSORS:]
        X = X_all[:, top_idx]
    else:
        X = X_all
    label_col = [c for c in df.columns if "attack" in c.lower() or "label" in c.lower()]
    labels = (df[label_col[0]] > 0).astype(int) if label_col else np.array([1 if i > len(df)*0.7 else 0 for i in range(len(df))])
    conds = np.zeros((len(X), 1), dtype=np.float32)
    return X, labels, conds, f"HAI ICS攻击(Top-{X.shape[1]})"

def load_xjtu():
    csv_dir = "/root/autodl-tmp/data/XJTU-SY/XJTU-SY_Bearing_Datasets"
    if not os.path.exists(csv_dir):
        csv_dir = "/root/autodl-tmp/data/XJTU-SY"
    cond_dirs = sorted(glob.glob(f"{csv_dir}/*"))
    all_data = []
    for d in cond_dirs[:1]:  # 第一个工况
        csvs = sorted(glob.glob(f"{d}/*.csv"))[:200]
        for fp in csvs:
            df = pd.read_csv(fp)
            cols = [c for c in df.columns if "vibr" in c.lower() or c in ["0","1","Horizontal","Vertical"] or "horiz" in c.lower() or "vert" in c.lower()]
            if len(cols) < 2:
                cols = list(df.columns[:2])
            data = df[cols].values.astype(np.float32)
            # 降采样25.6kHz→1Hz
            n_ds = len(data) // 25600
            if n_ds > 0:
                all_data.append(np.array([data[i*25600:(i+1)*25600].mean(axis=0) for i in range(n_ds)]))
    if not all_data:
        raise FileNotFoundError("No XJTU data found")
    X = np.concatenate(all_data, axis=0)
    X = np.nan_to_num(X)
    n = len(X)
    labels = np.zeros(n, dtype=int)
    labels[int(n*0.6):] = 1
    conds = np.zeros((n, 1), dtype=np.float32)
    return X, labels, conds, f"XJTU-SY轴承振动({X.shape[1]}通道,降采样1Hz)"

def load_skab():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    if not csvs:
        csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/*/*.csv"))
    dfs = [pd.read_csv(f, sep=";") for f in csvs]
    df = pd.concat(dfs, ignore_index=True)
    exclude = ["datetime", "anomaly", "changepoint"]
    sensor_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64", "float32"]]
    X = df[sensor_cols].values.astype(np.float32)
    X = np.nan_to_num(X)
    label_col = "anomaly" if "anomaly" in df.columns else df.columns[-1]
    labels = df[label_col].fillna(0).astype(int).values
    conds = np.zeros((len(X), 1), dtype=np.float32)
    return X, labels, conds, f"SKAB阀故障({len(sensor_cols)}传感器,{len(csvs)}文件)"

def load_tep():
    import pyreadr
    # 正常数据
    rdata = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_FaultFree_Training.RData")
    df_normal = rdata[list(rdata.keys())[0]]
    # 故障数据
    rdata_f = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_Faulty_Training.RData")
    df_faulty = rdata_f[list(rdata_f.keys())[0]]
    sensor_cols = [c for c in df_normal.columns if c not in ["faultNumber", "simulationRun", "sample"]]
    X_normal = df_normal[sensor_cols].values.astype(np.float32)
    X_faulty = df_faulty[sensor_cols].values.astype(np.float32)
    # Top-14选择（52变量太多会导致OOM）
    X_all = np.vstack([X_normal, X_faulty])
    X_all = np.nan_to_num(X_all)
    if len(sensor_cols) > MAX_SENSORS:
        variances = np.var(X_all, axis=0)
        top_idx = np.argsort(variances)[-MAX_SENSORS:]
        X_normal = X_normal[:, top_idx]
        X_faulty = X_faulty[:, top_idx]
        sensor_cols = [sensor_cols[i] for i in top_idx]
    # 降采样：TEP每500行是一个仿真run，取每50行均值（激进的降采样防OOM）
    def downsample(X, factor=50):
        n = len(X) // factor
        return np.array([X[i*factor:(i+1)*factor].mean(axis=0) for i in range(n)])
    X_normal_ds = downsample(X_normal)
    X_faulty_ds = downsample(X_faulty)
    # 限制故障数据量：正常5000行 + 故障2000行 → 异常率≈28.6%（平凡F1=0.445）
    # 避免异常率95%导致任务退化为预测多数类
    X_faulty_ds = X_faulty_ds[:2000]
    X = np.vstack([X_normal_ds, X_faulty_ds])
    X = np.nan_to_num(X)
    labels = np.concatenate([np.zeros(len(X_normal_ds)), np.ones(len(X_faulty_ds))])
    n_faults = df_faulty["faultNumber"].nunique() if "faultNumber" in df_faulty.columns else "?"
    conds = np.zeros((len(X), 1), dtype=np.float32)
    return X, labels, conds, f"TEP田纳西伊士曼({len(sensor_cols)}变量,{n_faults}故障)"

LOADERS = {"petrobras": load_petrobras, "phm2024": load_phm2024, "uci525": load_uci525, "hai": load_hai, "xjtu": load_xjtu, "skab": load_skab, "tep": load_tep}

# === 模型 ===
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
        if use_film: self.film = nn.Linear(cond_dim, lat * 2)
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

# === 主流程 ===
log("加载数据...")
X, labels, conds, ds_name = LOADERS[args.dataset]()
n_feat = X.shape[1]
log(f"  {ds_name}: {X.shape}, 异常率={labels.mean():.1%}")

# 窗口化
n = len(X)
windows, win_labels, win_conds = [], [], []
for t in range(W-1, n, STR):
    xw = X[t-W+1:t+1].T
    yw = 1 if labels[t-W+1:t+1].sum() > W//2 else 0
    wm = conds[t-W+1:t+1].mean(axis=0) if conds is not None else np.zeros(1)
    windows.append(xw); win_labels.append(yw); win_conds.append(wm)
windows = np.array(windows); win_labels = np.array(win_labels); win_conds = np.array(win_conds)
n_normal = int((win_labels == 0).sum())
n_anomaly = int((win_labels == 1).sum())
log(f"  窗口: {len(windows)} (正常={n_normal}, 异常={n_anomaly})")

if n_normal < 10 or n_anomaly < 5:
    log("  数据不足，跳过"); sys.exit(0)

# 分割
normal_idx = np.where(win_labels == 0)[0]
n_train = max(5, n_normal // 2)
n_val = max(3, n_normal // 5)
train_idx = normal_idx[:n_train]
val_idx = normal_idx[n_train:n_train+n_val]

# 归一化
mx = windows[train_idx].mean(axis=(0, 2))
sx = windows[train_idx].std(axis=(0, 2)) + 1e-6
mw = win_conds[train_idx].mean(axis=0) if N_COND > 0 else np.zeros(1)
sw = win_conds[train_idx].std(axis=0) + 1e-6 if N_COND > 0 else np.ones(1)

def norm_x(xw): return ((xw - mx[:, None]) / sx[:, None])
def norm_w(wm): return (wm - mw) / sw if N_COND > 0 else np.zeros(1)

train_tensors = [(torch.tensor(norm_x(windows[i]), dtype=torch.float32),
                  torch.tensor(norm_w(win_conds[i]), dtype=torch.float32)) for i in train_idx]
val_tensors = [(torch.tensor(norm_x(windows[i]), dtype=torch.float32),
                torch.tensor(norm_w(win_conds[i]), dtype=torch.float32)) for i in val_idx]

N_S = n_feat
torch.manual_seed(args.seed); np.random.seed(args.seed); torch.cuda.manual_seed_all(args.seed)

log("加载Chronos-2...")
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

head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_COND, use_film=USE_FILM).cuda()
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
        conds_b = torch.stack([train_tensors[i][1] for i in idx]).cuda() if USE_FILM else None
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h, conds_b)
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

# 评测
pipe.model.eval(); head.eval()
log("评测...")

val_scores = []
with torch.no_grad():
    for i in val_idx:
        x = torch.tensor(norm_x(windows[i]), dtype=torch.float32).cuda()
        c = torch.tensor(norm_w(win_conds[i]), dtype=torch.float32).unsqueeze(0).cuda() if USE_FILM else None
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h, c)
        val_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
val_scores = np.nan_to_num(np.array(val_scores))
thr_p99 = np.percentile(val_scores, 99)

test_scores = []
for i in range(len(windows)):
    x = torch.tensor(norm_x(windows[i]), dtype=torch.float32).cuda()
    c = torch.tensor(norm_w(win_conds[i]), dtype=torch.float32).unsqueeze(0).cuda() if USE_FILM else None
    with torch.no_grad():
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h, c)
        test_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
test_scores = np.nan_to_num(np.array(test_scores))
y = win_labels.astype(int)

del pipe, head; torch.cuda.empty_cache()

# 指标
pr_auc = average_precision_score(y, test_scores) if len(np.unique(y)) > 1 else 0
auc_roc = roc_auc_score(y, test_scores) if len(np.unique(y)) > 1 else 0.5
pred = (test_scores > thr_p99).astype(int)
f1 = f1_score(y, pred, zero_division=0)
fpr = float(np.mean(test_scores[y == 0] > thr_p99)) if (y == 0).sum() > 0 else 0

# AUC late
anomaly_idx = np.where(y == 1)[0]
if len(anomaly_idx) > 0:
    late_start = anomaly_idx[len(anomaly_idx) // 2]
    late_mask = np.zeros(len(y), dtype=bool)
    late_mask[late_start:] = True; late_mask = late_mask | (y == 0)
    auc_late = roc_auc_score(y[late_mask], test_scores[late_mask]) if len(np.unique(y[late_mask])) > 1 else 0.5
else:
    auc_late = 0.5

result = {
    "dataset": args.dataset, "ds_name": ds_name, "seed": args.seed,
    "config": {"W": W, "EP": EP, "BS": BS, "WD": WD, "use_film": USE_FILM, "n_feat": n_feat},
    "n_windows": len(windows), "n_normal": n_normal, "n_anomaly": n_anomaly,
    "auc_late": round(float(auc_late), 4), "auc_full": round(float(auc_roc), 4),
    "f1_p99": round(float(f1), 4), "pr_auc": round(float(pr_auc), 4), "fpr": round(fpr, 4),
    "time_sec": round(time.time() - t0, 1),
}
log(f"\n结果: AUC_l={auc_late:.4f} AUC_f={auc_roc:.4f} F1={f1:.4f} PR-AUC={pr_auc:.4f} FPR={fpr:.4f}")
log(f"配置: W={W} EP={EP} BS={BS} FiLM={USE_FILM} WD={WD} ({time.time()-t0:.0f}s)")

out_fp = os.path.join(OUT_DIR, f"e_cross_{args.dataset}_seed{args.seed}.json")
with open(out_fp, "w") as f: json.dump(result, f, indent=2, default=str)
log(f"保存: {out_fp}")
log("Done.")
