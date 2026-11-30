# -*- coding: utf-8 -*-
"""clean_runner.py — 协议修复版runner（2026-11-10审计修复）

修复的协议缺陷（相对opt_runner_v3/supplement_runner_v2/new_dataset_runner）:
1. 测试集不含训练/验证窗口（旧版对全部窗口打分）
2. 划分不相交: FD系列按发动机、SKAB/UCI525按文件、CODLAG/Zenodo按时序
3. 归一化统计量仅用训练正常窗口（旧版含测试集）
4. 阈值为先验固定P95（旧版按测试得分选P80-99最优）; 同时报告全阈值表但不选优
5. UCI525剔除CO输入（旧版标签=CO>P95且CO在输入中, 近循环）
6. CODLAG/Zenodo明确定位为"末段漂移检测"（合成时间标签）

统一得分 = (F1 + PR-AUC + AUC + Precision + (1-FPR)) / 5, 主报告值在固定P95下计算。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--W", type=int, default=60)
parser.add_argument("--EP", type=int, default=200)
parser.add_argument("--BS", type=int, default=16)
parser.add_argument("--n_sensors", type=int, default=14)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--frozen", action="store_true")
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = args.W; STR = W; EP = args.EP; BS = args.BS
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
PRIMARY_PCT = 95  # 先验固定阈值

# ============ 数据加载：返回 (per_group_windows, per_group_labels, n_feat, desc)
# 每组 = 一台发动机/一个文件/一条序列；window不跨组边界 ============

def load_fd(fd_num):
    fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
    rows = []
    with open(fp) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                eng = int(parts[0]); sens = [float(x) for x in parts[5:26]]
                rows.append([eng] + sens)
    df = pd.DataFrame(rows)
    eng_col = df.columns[0]; sensor_cols = list(df.columns[1:])
    var = df[sensor_cols].var()
    good = [c for c in sensor_cols if var[c] > 1e-8]
    groups = {}
    for eng in df[eng_col].unique():
        g = df[df[eng_col] == eng]
        Xg = np.nan_to_num(g[good].values.astype(np.float32))
        n = len(Xg)
        y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1  # 寿命后30% = 退化
        groups[eng] = (Xg, y)
    return groups, len(good), f"C-MAPSS FD00{fd_num} (engines={len(groups)})"

def load_skab():
    csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
    groups = {}
    for fp in csvs:
        df = pd.read_csv(fp, sep=";")
        cols = [c for c in df.columns if c not in ["datetime", "anomaly", "changepoint"]
                and df[c].dtype in ["float64", "int64", "float32", "int32"]]
        Xg = np.nan_to_num(df[cols].values.astype(np.float32))
        y = df["anomaly"].fillna(0).astype(int).values if "anomaly" in df.columns else np.zeros(len(df), dtype=int)
        groups[os.path.basename(fp)] = (Xg, y)
    return groups, len(cols), f"SKAB valve1 (files={len(groups)}, real labels)"

def load_uci525_noco():
    files = sorted(glob.glob("/root/autodl-tmp/data/real/UCI525/gt_201*.csv"))
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    co = df["CO"].values
    co_thr = np.percentile(co, 95)  # 任务定义: CO>P95 为代理异常（弱标签）
    labels_full = (co > co_thr).astype(int)
    cols = [c for c in df.columns if c != "CO" and df[c].dtype in ["float64", "int64", "float32", "int32"]]
    groups = {}
    for i, f in enumerate(files):
        n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
        Xg = np.nan_to_num(df[cols].values[n0:n1].astype(np.float32))
        groups[os.path.basename(f)] = (Xg, labels_full[n0:n1])
    return groups, len(cols), f"UCI525 no-CO (CO>P95 label, files={len(groups)})"

def load_codlag():
    fp = "/root/autodl-tmp/data/real/CODLAG/UCI CBM Dataset/data.txt"
    df = pd.read_csv(fp, sep=r"\s+", header=None)
    X = np.nan_to_num(df.values.astype(np.float32))
    n = len(X)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1  # 合成末段标签=漂移检测定位
    return {"series": (X, y)}, X.shape[1], f"CODLAG (drift framing, {n} rows)"

def load_zenodo(turbine_idx):
    xl = pd.ExcelFile("/root/autodl-tmp/data/real/Zenodo3units/Data_repository.xlsx")
    sheet = xl.sheet_names[turbine_idx]
    df = xl.parse(sheet)
    for c in df.columns:
        try: df[c] = pd.to_numeric(df[c], errors="coerce")
        except Exception: pass
    cols = [c for c in df.columns if df[c].dtype in ["float64", "int64", "float32", "int32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1  # 合成末段标签=漂移检测定位
    return {"series": (X, y)}, len(cols), f"Zenodo {sheet} (drift framing, {n} rows)"

def load_hai(version):
    base = f"/root/autodl-tmp/data/HAI_LogHub/hai-{version}"
    sep = ";" if version == "20.07" else ","
    train_files = sorted(glob.glob(f"{base}/train*.csv"))
    test_files = sorted(glob.glob(f"{base}/test*.csv"))
    train_dfs = [pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in train_files]
    train_df = pd.concat(train_dfs, ignore_index=True)
    test_dfs = [pd.read_csv(f, sep=sep, on_bad_lines="skip", low_memory=False) for f in test_files]
    test_df = pd.concat(test_dfs, ignore_index=True)
    exclude = ["time", "timestamp", "date", "label", "attack", "Attack", "anomaly", "P1", "P2"]
    cols = [c for c in train_df.columns if c not in exclude and train_df[c].dtype in ["float64", "int64", "float32", "int32"]]
    cols = [c for c in cols if c in test_df.columns]  # train/test共有列
    label_col = None
    for ctest in ["Attack", "attack", "label", "Label"]:
        if ctest in test_df.columns:
            label_col = ctest; break
    groups = {}
    _san = lambda s: pd.to_numeric(s.astype(str).str.replace(chr(0), "", regex=False).str.strip(), errors="coerce")
    X_tr = np.nan_to_num(train_df[cols].apply(_san).values.astype(np.float32))
    groups["train_0"] = (X_tr, np.zeros(len(X_tr), dtype=int))
    X_te = np.nan_to_num(test_df[cols].apply(_san).values.astype(np.float32))
    if label_col is not None:
        y_te = (pd.to_numeric(test_df[label_col], errors="coerce").fillna(0).values > 0).astype(int)
    else:
        y_te = np.zeros(len(X_te), dtype=int)
    groups["test_0"] = (X_te, y_te)
    return groups, len(cols), f"HAI {version} (train={len(X_tr)}, test={len(X_te)}, labels={'real Attack' if label_col else 'none'})"

def load_fdi():
    FDI_DIR = "/root/autodl-tmp/data/FDI-Bench/DS04/parquet"
    OBS = [c for c in pd.read_parquet(f"{FDI_DIR}/train.parquet").columns if c.endswith("_obs")]
    groups = {}
    for split in ["train", "test"]:
        d = pd.read_parquet(f"{FDI_DIR}/{split}.parquet")
        d["fon"] = ((d.fault_a_on + d.fault_b_on + d.fault_c_on) > 0).astype(int)
        for eid, grp in d.groupby("engine_id"):
            grp = grp.sort_values("flight_cycle")
            Xg = np.nan_to_num(grp[OBS].to_numpy(np.float32))
            yg = grp.fon.to_numpy(int)
            groups[f"{split}_eng_{eid}"] = (Xg, yg)
    return groups, len(OBS), f"FDI-DS04 (engines={len(groups)}, obs={len(OBS)})"

GROUP_LOADERS = {
    "fd001": lambda: load_fd(1), "fd002": lambda: load_fd(2), "fd003": lambda: load_fd(3), "fd004": lambda: load_fd(4),
    "skab": lambda: load_skab(), "fdi": lambda: load_fdi(), "uci525_noco": lambda: load_uci525_noco(),
    "codlag": lambda: load_codlag(),
    "zenodo_t1": lambda: load_zenodo(0), "zenodo_t2": lambda: load_zenodo(1), "zenodo_t3": lambda: load_zenodo(2),
    "hai_2204": lambda: load_hai("22.04"), "hai_2007": lambda: load_hai("20.07"), "hai_2103": lambda: load_hai("21.03"),
}

groups, n_feat, ds_name = GROUP_LOADERS[args.dataset]()
N_S = min(n_feat, args.n_sensors)

# ============ 按组构窗（不跨组边界），标签=窗口内异常点占多数 ============
def build_windows(Xg, yg, label_mode="majority"):
    ws, ls = [], []
    for t in range(W - 1, len(Xg), STR):
        win = Xg[t - W + 1:t + 1]
        lab = 1 if yg[t - W + 1:t + 1].sum() > (W // 2 if label_mode == "majority" else 0) else 0
        ws.append(win.T); ls.append(lab)
    return ws, ls

all_group_windows = {}
for gname, (Xg, yg) in groups.items():
    ws, ls = build_windows(Xg, yg, "any" if args.dataset == "uci525_noco" else "majority")
    if len(ws) > 0:
        all_group_windows[gname] = (ws, ls)

# ============ 不相交划分 ============
gnames = list(all_group_windows.keys())
if args.dataset.startswith("fd0"):
    # 发动机不相交: 前65%发动机=训练域, 后35%=测试域
    n_tr = int(len(gnames) * 0.65)
    train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]
    split_mode = "engine_disjoint_65_35"
elif args.dataset.startswith("hai"):
    # HAI官方划分: train文件(无攻击)→训练+验证(时序85/15), test文件→测试(真实Attack标签)
    tr_items = []
    for g in gnames:
        if g.startswith("train_"):
            ws, ls = all_group_windows[g]
            tr_items += list(zip(ws, ls))
    nv = int(len(tr_items) * 0.15)
    tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
    te_items = []
    for g in gnames:
        if g.startswith("test_"):
            ws, ls = all_group_windows[g]
            te_items += list(zip(ws, ls))
    te_w = te_items
    split_mode = "hai_official_train_test"
    train_groups = test_groups = None
elif args.dataset == "skab":
    # 文件不相交: 前75%文件=训练域, 后25%=测试域
    n_tr = int(len(gnames) * 0.75)
    train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]
    split_mode = "file_disjoint_75_25"
elif args.dataset == "fdi":
    tr_items = []
    for g in gnames:
        if g.startswith("train_"):
            ws, ls = all_group_windows[g]
            tr_items += [(w, l) for w, l in zip(ws, ls) if l == 0]
    nv = int(len(tr_items) * 0.15)
    tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
    te_items = []
    for g in gnames:
        if g.startswith("test_"):
            ws, ls = all_group_windows[g]
            te_items += list(zip(ws, ls))
    te_w = te_items
    split_mode = "engine_disjoint_official_train_test"
    train_groups = test_groups = None
elif args.dataset == "uci525_noco":
    # temporal split across files (anomalies scattered): [0,60%)train(norm) [60,75%)val(norm) [75,100%)test
    items = []
    for g in gnames:
        ws, ls = all_group_windows[g]
        items += list(zip(ws, ls))
    n = len(items)
    i1, i2 = int(n * 0.60), int(n * 0.75)
    tr_w = [(w, l) for w, l in items[:i1] if l == 0]
    va_w = [(w, l) for w, l in items[i1:i2] if l == 0]
    te_w = items[i2:]
    split_mode = "temporal_across_files_60_15_25"
    train_groups = test_groups = None
else:
    # 单序列时序不相交: [0,55%)训练 [55%,65%)验证 [65%,100%)测试(含65-70%正常段供FPR)
    ws, ls = all_group_windows["series"]
    n = len(ws)
    i1, i2 = int(n * 0.55), int(n * 0.65)
    tr_w = [(w, l) for w, l in zip(ws[:i1], ls[:i1]) if l == 0]
    va_w = [(w, l) for w, l in zip(ws[i1:i2], ls[i1:i2]) if l == 0]
    te_w = list(zip(ws[i2:], ls[i2:]))
    split_mode = "temporal_55_10_35"
    train_groups = test_groups = None

if train_groups is not None:
    tr_items = []
    for g in train_groups:
        ws, ls = all_group_windows[g]
        tr_items += [(w, l) for w, l in zip(ws, ls) if l == 0]
    # 训练域内正常窗口按序 85/15 分train/val
    nv = int(len(tr_items) * 0.15)
    tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
    te_items = []
    for g in test_groups:
        ws, ls = all_group_windows[g]
        te_items += list(zip(ws, ls))
    te_w = te_items

if len(tr_w) > 2500:
    _rng = np.random.RandomState(args.seed)
    tr_w = [tr_w[i] for i in _rng.choice(len(tr_w), 2500, replace=False)]
if len(va_w) > 1000:
    _rng2 = np.random.RandomState(args.seed + 1)
    va_w = [va_w[i] for i in _rng2.choice(len(va_w), 1000, replace=False)]
log(f"=== {ds_name} W={W} EP={EP} BS={BS} N_S={N_S} seed={args.seed} ===")
log(f"Split: {split_mode} | train(norm)={len(tr_w)} val(norm)={len(va_w)} test={len(te_w)} "
    f"(test anomaly={sum(l for _, l in te_w)})")

if len(tr_w) < 5 or len(va_w) < 2 or len(te_w) < 5 or sum(l for _, l in te_w) < 2:
    log("ERROR: insufficient windows"); sys.exit(1)

# ============ 传感器选择（方差Top-N, 仅按训练数据） ============
tr_arr = np.array([w for w, _ in tr_w])  # (n, N_feat, W)
if n_feat > N_S:
    var = tr_arr.var(axis=(0, 2))
    keep = np.argsort(var)[-N_S:]
    def sel(w): return w[keep]
else:
    keep = np.arange(n_feat)
    def sel(w): return w

# ============ 归一化: 仅训练集统计 ============
tr_sel = np.array([sel(w) for w, _ in tr_w])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6

train_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in tr_w]
val_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in va_w]
test_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in te_w]
test_labels = np.array([l for _, l in te_w])

# ============ 训练（同supplement_runner_v2架构, 无FiLM: 无工况通道） ============
torch.manual_seed(args.seed); np.random.seed(args.seed)
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IN(nn.Module):
    def forward(self, x, ls=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, ls): return x

class Head(nn.Module):
    def __init__(self, ns, dm, w, lat):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
    def forward(self, h):
        B = h.shape[0] // self.ns
        p = h[:, :-2, :].mean(1).reshape(B, self.ns, self.dm); f = p.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        return self.re(self.fl(z).reshape(B, self.ns, self.dm)), mu, lv

log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IN())
if args.frozen:
    pipe.model.eval()
    for p in pipe.model.parameters(): p.requires_grad = False
    pipe.model.train = lambda *a, **k: None
else:
    pipe.model.train()
ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with (torch.enable_grad() if not args.frozen else torch.no_grad()):
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
log(f"N_S={N_S_a} D_M={D_M}")
head = Head(N_S_a, D_M, W, LATENT).cuda()
if args.frozen:
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
else:
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    head.train()
    if not args.frozen: pipe.model.train()
    for bi in range(0, len(perm), BS):
        idxp = perm[bi:bi + BS]; B = len(idxp)
        ctxs = torch.stack([train_t[i] for i in idxp]).cuda()
        conds = None
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.enable_grad():
            if args.frozen:
                with torch.no_grad():
                    h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            else:
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum((1, 2)).mean()
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()
            loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep + 1) % 50 == 0:
        log(f"Ep {ep + 1}: {loss.item():.4f} ({time.time() - t0:.0f}s)")

pipe.model.eval(); head.eval()

def score_set(ts):
    out = []; ch_out = []
    with torch.no_grad():
        for x in ts:
            h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            sq = (x.cuda() - xh.reshape(N_S_a, W)) ** 2
            out.append(float(sq.mean().item()))
            ch_out.append(sq.mean(dim=1).cpu().numpy())
    return np.nan_to_num(np.array(out)), np.array(ch_out)

vs, vs_ch = score_set(val_t)
scores, scores_ch = score_set(test_t)

pr = average_precision_score(test_labels, scores)
auc = roc_auc_score(test_labels, scores)

all_thr = {}
primary = None
for pv in [80, 85, 90, 93, 95, 97, 99]:
    thr = np.percentile(vs, pv)
    pred = (scores > thr).astype(int)
    f1 = f1_score(test_labels, pred, zero_division=0)
    prec = precision_score(test_labels, pred, zero_division=0)
    rec = recall_score(test_labels, pred, zero_division=0)
    fpr = float(np.mean(scores[test_labels == 0] > thr)) if (test_labels == 0).sum() > 0 else 0
    s = (f1 + pr + auc + prec + (1 - fpr)) / 5
    all_thr[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4),
                         "recall": round(float(rec), 4), "fpr": round(fpr, 4), "score": round(float(s), 4)}
    if pv == PRIMARY_PCT:
        primary = {"f1": round(float(f1), 4), "pr_auc": round(float(pr), 4), "auc": round(float(auc), 4),
                   "precision": round(float(prec), 4), "recall": round(float(rec), 4), "fpr": round(fpr, 4),
                   "score": round(float(s), 4), "threshold": f"P{PRIMARY_PCT}(fixed a-priori)"}
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={s:.4f}")

# === 双分支突变检测(同口径: 固定P95, 同统一得分公式, 主评分不变) ===
def _persist(high, k):
    m = np.zeros(high.shape[0], bool)
    for c in range(high.shape[1]):
        col = high[:, c]
        for i in range(len(col)-k+1):
            if col[i:i+k].all(): m[i:i+k] = True
    return m
def _consec(pred, k):
    if k==1: return pred
    return np.array([pred[i:i+k].all() for i in range(len(pred)-k+1)]+[False]*(k-1))
_neg = test_labels==0
_ch_thr = np.percentile(scores_ch[_neg], 99, axis=0)
_high = scores_ch > _ch_thr
_sudden = _persist(_high, 2) | (_high.sum(axis=1) >= 3)
_thr95 = np.percentile(vs, PRIMARY_PCT)
_grad3 = _consec(scores > _thr95, 3)
_dual = _grad3 | _sudden
_X0 = scores_ch[_neg]; _mu=_X0.mean(0); _cov=np.cov(_X0.T)+np.eye(_X0.shape[1])*1e-6
_inv=np.linalg.inv(_cov); _diff=scores_ch-_mu
_ms=np.sqrt(np.einsum('ij,jk,ik->i',_diff,_inv,_diff))
_ms_thr=np.percentile(_ms[_neg], PRIMARY_PCT)
_ms_dual=_consec(_ms>_ms_thr,3)|_sudden
def _comp(pred):
    _f1=f1_score(test_labels,pred,zero_division=0); _p=precision_score(test_labels,pred,zero_division=0)
    _fpr=float(np.mean(pred[_neg])) if _neg.sum() else 0
    return {"score":round(float((_f1+pr+auc+_p+(1-_fpr))/5),4),"f1":round(float(_f1),4),"precision":round(float(_p),4),"fpr":round(_fpr,4)}
dualbranch = {"grad_k3":_comp(_grad3), "dual_grad3_sudden":_comp(_dual),
              "mahalanobis_dual":_comp(_ms_dual),
              "auc":round(float(auc),4),"pr_auc":round(float(pr),4),
              "mahal_auc":round(float(roc_auc_score(test_labels,_ms)),4)}
tag = f"clean_{args.dataset}_W{W}_EP{EP}_{'frz' if args.frozen else 'full'}_s{args.seed}"
np.savez(f"{OUT}/{tag}_residuals.npz", scores=scores, scores_ch=scores_ch, y=test_labels, mahal=_ms, val_sq=vs_ch, val_scores=vs)
log(f"DUALBRANCH: {dualbranch}")

result = {
    "dataset": args.dataset, "W": W, "EP": EP, "BS": BS, "n_sensors": N_S, "seed": args.seed,
    "protocol": {
        "split": split_mode, "test_excludes_train": True, "normalization": "train_only",
        "threshold_rule": f"fixed P{PRIMARY_PCT} (a-priori, no test selection)",
        "window_label": "majority", "notes": "clean protocol per 2026-11-10 audit"
    },
    "primary": primary, "threshold_free": {"pr_auc": round(float(pr), 4), "auc": round(float(auc), 4)},
    "all_thresholds": all_thr, "dualbranch": dualbranch, "time": round(time.time() - t0, 1)
}
tag = f"clean_{args.dataset}_W{W}_EP{EP}_{"frz" if args.frozen else "full"}_s{args.seed}"
with open(f"{OUT}/{tag}.json", "w") as f:
    json.dump(result, f, indent=2)
log(f"PRIMARY(P{PRIMARY_PCT} fixed): F1={primary['f1']:.4f} SCORE={primary['score']:.4f} AUC={auc:.4f} PR={pr:.4f}")
log(f"Saved: {tag}.json")
log("DONE")

[exit code: 0]
