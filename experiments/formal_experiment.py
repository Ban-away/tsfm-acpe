# -*- coding: utf-8 -*-
"""正式实验：全量数据×多类型数据×统一8指标。

数据集与配置:
- DS02: 新配置(W60/EP300), 9/9全量, 5种子已完成(引用)
- DS01: 新配置(W60/EP300), 10/10全量
- FD001: 旧配置(W90/EP50), 100/100全量
- FD004: 旧配置(W90/EP50), 249/249全量(之前仅用100)
- Petrobras: 新配置(W60/EP300), 全量, 补AUC
- PHM2024: 旧配置(W90/EP50), 全量, 补完整指标
- PHM2025: 跳过(数据限制)

统一: 阈值从训练数据P95, 8指标完整, 检测延迟各机组详情
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
import h5py, pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.2, use_film=True):
        super().__init__(); self.n_ch=n_ch; self.dm=dm; self.use_film=use_film
        self.ve=nn.Linear(win,dm); self.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        self.enc=nn.TransformerEncoder(el,nl); ed=n_ch*dm
        self.mu=nn.Linear(ed,la); self.lv=nn.Linear(ed,la)
        if use_film: self.film=nn.Linear(cd,la*2)
        self.fl=nn.Linear(la,ed); self.rc=nn.Linear(dm,win)
    def forward(self,x,cond=None):
        B=x.shape[0]; h=self.ve(x)+self.pe; h=self.enc(h).reshape(B,-1)
        mu=self.mu(h); lv=self.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if self.use_film and cond is not None:
            g,b=self.film(cond).chunk(2,-1); z=z*(1+g)+b
        h2=self.fl(z).reshape(B,self.n_ch,self.dm); return self.rc(h2),mu,lv

def train_model(norm_tensors, n_ch, n_w, W, EP, LR, DR, WD, use_film, seed=42):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = iTransVAEFiLM(n_ch, W, 128, 4, 3, 64, n_w, DR, use_film).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    BS = 64; BETA = 0.001
    tx = torch.stack([t[0] for t in norm_tensors]).cuda()
    tc = torch.stack([t[1] for t in norm_tensors]).cuda() if use_film else None
    for ep in range(EP):
        perm = np.random.permutation(len(norm_tensors)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; bx = tx[idx]
            bc = tc[idx] if use_film else None
            xh, mu, lv = model(bx, bc)
            r = nn.functional.mse_loss(xh, bx, reduction='none').sum((1,2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
            loss = r + BETA * kl; opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
        if (ep+1) % 100 == 0: log(f"    Ep {ep+1}: loss={loss.item():.4f}")
    # 训练误差设阈值
    model.eval(); train_err = []
    with torch.no_grad():
        for bi in range(0, len(tx), BS):
            bx = tx[bi:bi+BS]; bc = tc[bi:bi+BS] if use_film else None
            xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    thr = np.percentile(np.array(train_err), 95)
    del tx
    if use_film: del tc
    return model, thr

def eval_full(model, thr, test_units_data, W, STR, use_film, mx, sx, mw, sw, label_type="onset"):
    """统一评测：8指标 + 各机组检测延迟详情"""
    BS = 64; model.eval()
    all_s = []; all_y = []; all_yl = []; unit_details = []
    for u, td in test_units_data.items():
        X = td["X"]; Wm = td.get("W"); cyc = td["cyc"]
        if label_type == "onset":
            onset = td["onset"]; t_s = onset
        else:
            t_s = td["t_s"]
        wt = window_ends(X.shape[0], W, 1, STR)
        sc = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            bx = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
            bc = None
            if use_film and Wm is not None:
                bc = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(wt)])
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= t_s
        yl = wt_cyc >= t_s + 0.5*(cyc.max()-t_s)
        all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)
        # 检测延迟
        consec = 0; alarm = -1
        for i, e in enumerate(sc):
            if e > thr: consec += 1
            else: consec = 0
            if consec >= 3 and alarm < 0: alarm = i
        if alarm >= 0:
            alarm_cyc = wt_cyc[alarm]
            t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else t_s
            delay = int(alarm_cyc - t_s_cyc)
            unit_details.append({"unit": u, "alarm_cyc": int(alarm_cyc), "t_s_cyc": int(t_s_cyc), "delay": delay, "early": delay < 0})
        else:
            unit_details.append({"unit": u, "alarm_cyc": -1, "t_s_cyc": int(t_s), "delay": None, "early": False})
    # 汇总
    all_s = np.asarray(all_s, dtype=np.float64)
    all_y = np.asarray(all_y, dtype=bool)
    all_yl = np.asarray(all_yl, dtype=bool)
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    pred = all_s > thr
    TP = int(np.sum(pred & all_y)); FP = int(np.sum(pred & ~all_y))
    FN = int(np.sum(~pred & all_y)); TN = int(np.sum(~pred & ~all_y))
    total = TP+FP+FN+TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/total if total > 0 else 0
    n_early = sum(1 for d in unit_details if d["early"])
    n_units = len(unit_details)
    return {"auc_late": float(auc_l), "auc_full": float(auc_f), "f1": float(f1),
            "prec": float(prec), "rec": float(rec), "fpr": float(fpr),
            "fnr": float(fnr), "acc": float(acc), "n_early": n_early, "n_units": n_units,
            "unit_details": unit_details}

def eval_point_anomaly(model, thr, normal_scores, abnormal_scores):
    """PHM2024点异常：normal vs abnormal AUC"""
    all_s = np.concatenate([normal_scores, abnormal_scores])
    all_y = np.concatenate([np.zeros(len(normal_scores), dtype=bool),
                            np.ones(len(abnormal_scores), dtype=bool)])
    auc = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    pred = all_s > thr
    TP = int(np.sum(pred & all_y)); FP = int(np.sum(pred & ~all_y))
    FN = int(np.sum(~pred & all_y)); TN = int(np.sum(~pred & ~all_y))
    total = TP+FP+FN+TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/total if total > 0 else 0
    return {"auc_late": float(auc), "auc_full": float(auc), "f1": float(f1),
            "prec": float(prec), "rec": float(rec), "fpr": float(fpr),
            "fnr": float(fnr), "acc": float(acc), "n_early": 0, "n_units": 0,
            "unit_details": [], "note": "点异常，无检测延迟"}

# ============================================================
# 数据加载函数
# ============================================================
def load_ncmapss(ds_path, train_units, test_units):
    with h5py.File(ds_path, "r") as f:
        all_units = []
        for sp in ("dev", "test"):
            units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
            all_units.extend([(u, sp) for u in units])
    unit_data = {}
    with h5py.File(ds_path, "r") as f:
        for u, sp in all_units:
            if u not in train_units and u not in test_units: continue
            A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; Wm = f[f"W_{sp}"][:]
            m = A[:, 0] == u; cyc = A[m, 1].astype(int); hs = A[m, 3].astype(float)
            unit_data[u] = {"X": X[m].astype(np.float32), "W": Wm[m].astype(np.float32),
                            "cyc": cyc, "hs": hs, "first_row": int(np.argmax(m))}
    for u in unit_data:
        hs = unit_data[u]["hs"]; cyc = unit_data[u]["cyc"]
        hs_c = pd.Series(hs).groupby(cyc).mean()
        t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
        unit_data[u]["t_s"] = t_s
    all_X = [unit_data[u]["X"] for u in train_units if u in unit_data]
    all_W = [unit_data[u]["W"] for u in train_units if u in unit_data]
    ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0)+1e-6
    aw = np.concatenate(all_W); mw = aw.mean(0); sw = aw.std(0)+1e-6
    n_ch = all_X[0].shape[1]; n_w = all_W[0].shape[1]
    return unit_data, train_units, test_units, mx, sx, mw, sw, n_ch, n_w

def make_ncmapss_tensors(unit_data, train_units, W, STR, mx, sx, mw, sw):
    norm = []
    for u in train_units:
        if u not in unit_data: continue
        X, Wm, cyc = unit_data[u]["X"], unit_data[u]["W"], unit_data[u]["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                xn = (X[t-W+1:t+1]-mx)/sx; wn = (Wm[t-W+1:t+1].mean(0)-mw)/sw
                norm.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    return norm

def load_cmapss(fd, max_train=None, max_test=None):
    data_dir = "/root/autodl-tmp/pilot/data/C-MAPSS"
    names = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(os.path.join(data_dir, f"train_{fd}.txt"), sep=r"\s+", header=None, names=names)
    EXCLUDE = {"s1","s5","s6","s10","s16","s18","s19"}
    KEEP = [f"s{i}" for i in range(1,22) if f"s{i}" not in EXCLUDE]; OP = ["op1", "op2", "op3"]
    all_units = sorted(df["unit"].unique())
    if max_train is None: max_train = len(all_units) // 2
    if max_test is None: max_test = len(all_units) - max_train
    train_u = all_units[:max_train]; test_u = all_units[max_train:max_train+max_test]
    def get_onset(u):
        udf = df[df["unit"]==u].sort_values("cycle"); n = len(udf)
        rul = n - np.arange(n)
        return int(np.argmax(rul < 125)) if (rul < 125).any() else n
    all_X = []; norm = []
    for u in train_u:
        udf = df[df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32); Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int); onset = get_onset(u); all_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t < onset:
                norm.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(0)))
    ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0)+1e-6
    aw = np.concatenate([df[df["unit"]==u][OP].to_numpy(np.float32) for u in train_u])
    mw = aw.mean(0); sw = aw.std(0)+1e-6
    norm_t = [(torch.tensor(((xw-mx)/sx).T, dtype=torch.float32), torch.tensor((ww-mw)/sw, dtype=torch.float32)) for xw, ww in norm]
    test_data = {}
    for u in test_u:
        udf = df[df["unit"]==u].sort_values("cycle")
        test_data[u] = {"X": udf[KEEP].to_numpy(np.float32), "W": udf[OP].to_numpy(np.float32),
                        "cyc": udf["cycle"].to_numpy(int), "onset": get_onset(u)}
    return norm_t, test_data, mx, sx, mw, sw, len(KEEP), len(OP)

def load_petrobras():
    csv_path = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"
    df = pd.read_csv(csv_path)
    META = ["role", "offset_seconds"]
    sensors = [c for c in df.columns if c not in META]
    roles = list(dict.fromkeys(df["role"].tolist()))
    segments = {}
    for r in roles:
        seg = df[df["role"] == r].reset_index(drop=True)
        segments[r] = seg[sensors].to_numpy(np.float32)
    normal = segments[roles[0]]
    mu = normal.mean(0); sigma = normal.std(0)+1e-6
    norm = []
    wt = window_ends(normal.shape[0], W, 1, STR)
    for t in wt:
        xn = (normal[t-W+1:t+1]-mu)/sigma
        norm.append((torch.tensor(xn.T, dtype=torch.float32), torch.zeros(1)))
    test_data = {}
    for r in roles[1:]:
        test_data[r] = {"X": segments[r], "W": None, "cyc": np.arange(len(segments[r])),
                        "onset": 0, "role": r}
    return norm, test_data, mu, sigma, len(sensors), roles

def load_phm2024():
    phm_dir = "/root/autodl-tmp/data/PHM"
    X_df = pd.read_csv(os.path.join(phm_dir, "X_train.csv"))
    y_df = pd.read_csv(os.path.join(phm_dir, "y_train.csv"))
    sensors = ["trq_measured","oat","mgt","pa","ias","np","ng"]
    df = X_df.merge(y_df[["id","faulty"]], on="id")
    normal = df[df["faulty"]==0][sensors].to_numpy(np.float32)
    abnormal = df[df["faulty"]==1][sensors].to_numpy(np.float32)
    mu = normal.mean(0); sigma = normal.std(0)+1e-6
    norm = []
    wt = window_ends(normal.shape[0], W, 1, STR)
    for t in wt:
        xn = (normal[t-W+1:t+1]-mu)/sigma
        norm.append((torch.tensor(xn.T, dtype=torch.float32), torch.zeros(1)))
    return norm, normal, abnormal, mu, sigma, len(sensors)

# ============================================================
# Main
# ============================================================
all_results = {}

# --- DS01 (新配置) ---
log("\n=== DS01 (新配置 W=60, EP=300) ===")
W, STR, EP, LR, DR, WD = 60, 60, 300, 0.002, 0.2, 0.001
ds01_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
ud, tu, te, mx, sx, mw, sw, n_ch, n_w = load_ncmapss(ds01_path, list(range(1,9)), [9,10])
norm = make_ncmapss_tensors(ud, tu, W, STR, mx, sx, mw, sw)
log(f"  训练窗:{len(norm)} 通道:{n_ch} 工况:{n_w}")
model, thr = train_model(norm, n_ch, n_w, W, EP, LR, DR, WD, use_film=True)
td = {u: ud[u] for u in te}
r = eval_full(model, thr, td, W, STR, True, mx, sx, mw, sw, label_type="t_s")
all_results["DS01"] = r
log(f"  AUC(late)={r['auc_late']:.4f} F1={r['f1']:.4f} 漏报率={r['fnr']:.4f} 误报率={r['fpr']:.4f} 提前={r['n_early']}/{r['n_units']}")
del model; gc.collect(); torch.cuda.empty_cache()

# --- FD001 (旧配置) ---
log("\n=== FD001 (旧配置 W=90, EP=50) ===")
W, STR, EP, LR, DR, WD = 90, 60, 50, 1e-3, 0.1, 0.1
norm, td, mx, sx, mw, sw, n_ch, n_w = load_cmapss("FD001", max_train=80, max_test=20)
log(f"  训练窗:{len(norm)} 通道:{n_ch} 工况:{n_w} 测试机组:{len(td)}")
model, thr = train_model(norm, n_ch, n_w, W, EP, LR, DR, WD, use_film=True)
r = eval_full(model, thr, td, W, STR, True, mx, sx, mw, sw, label_type="onset")
all_results["FD001"] = r
log(f"  AUC(late)={r['auc_late']:.4f} F1={r['f1']:.4f} 漏报率={r['fnr']:.4f} 误报率={r['fpr']:.4f} 提前={r['n_early']}/{r['n_units']}")
del model; gc.collect(); torch.cuda.empty_cache()

# --- FD004 (旧配置, 全量249机组) ---
log("\n=== FD004 (旧配置 W=90, EP=50, 全量249机组) ===")
W, STR, EP, LR, DR, WD = 90, 60, 50, 1e-3, 0.1, 0.1
norm, td, mx, sx, mw, sw, n_ch, n_w = load_cmapss("FD004", max_train=200, max_test=49)
log(f"  训练窗:{len(norm)} 通道:{n_ch} 工况:{n_w} 测试机组:{len(td)}")
model, thr = train_model(norm, n_ch, n_w, W, EP, LR, DR, WD, use_film=True)
r = eval_full(model, thr, td, W, STR, True, mx, sx, mw, sw, label_type="onset")
all_results["FD004"] = r
log(f"  AUC(late)={r['auc_late']:.4f} F1={r['f1']:.4f} 漏报率={r['fnr']:.4f} 误报率={r['fpr']:.4f} 提前={r['n_early']}/{r['n_units']}")
del model; gc.collect(); torch.cuda.empty_cache()

# --- Petrobras (新配置, 补AUC) ---
log("\n=== Petrobras (新配置 W=60, EP=300, 补AUC) ===")
W, STR, EP, LR, DR, WD = 60, 60, 300, 0.002, 0.2, 0.001
norm, td, mu, sigma, n_ch, roles = load_petrobras()
log(f"  训练窗:{len(norm)} 传感器:{n_ch} 段:{roles}")
model, thr = train_model(norm, n_ch, 1, W, EP, LR, DR, WD, use_film=False)
# 计算各段分数
BS = 64; model.eval()
seg_scores = {}; all_normal_s = []; all_abnormal_s = []
for r_name, seg_td in td.items():
    X = seg_td["X"]; wt = window_ends(X.shape[0], W, 1, STR)
    sc = []
    for bi in range(0, len(wt), BS):
        wb = wt[bi:bi+BS]
        bx = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu)/sigma).T, dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh, _, _ = model(bx, None); sq = (bx - xh) ** 2
            sc.extend(sq.mean(2).max(1).values.cpu().numpy())
    sc = np.array(sc[:len(wt)])
    seg_scores[r_name] = sc
    all_abnormal_s.extend(sc)
# normal段分数(训练集)
norm_scores = []
with torch.no_grad():
    tx = torch.stack([t[0] for t in norm]).cuda()
    for bi in range(0, len(tx), BS):
        bx = tx[bi:bi+BS]
        xh, _, _ = model(bx, None); sq = (bx - xh) ** 2
        norm_scores.extend(sq.mean(2).max(1).values.cpu().numpy())
norm_scores = np.array(norm_scores)
r = eval_point_anomaly(model, thr, norm_scores, np.array(all_abnormal_s))
r["seg_scores"] = {k: len(v) for k, v in seg_scores.items()}
all_results["Petrobras"] = r
log(f"  AUC={r['auc_late']:.4f} F1={r['f1']:.4f} 检出率={r['rec']:.4f}")
del model, tx; gc.collect(); torch.cuda.empty_cache()

# --- PHM2024 (旧配置, 补完整指标) ---
log("\n=== PHM2024 (旧配置 W=90, EP=50, 补完整指标) ===")
W, STR, EP, LR, DR, WD = 90, 60, 50, 1e-3, 0.1, 0.1
norm, normal_raw, abnormal_raw, mu, sigma, n_ch = load_phm2024()
log(f"  训练窗:{len(norm)} 传感器:{n_ch} normal:{len(normal_raw)} abnormal:{len(abnormal_raw)}")
model, thr = train_model(norm, n_ch, 1, W, EP, LR, DR, WD, use_film=False)
# 计算normal和abnormal分数
BS = 64; model.eval()
def get_scores(data):
    wt = window_ends(data.shape[0], W, 1, STR); sc = []
    for bi in range(0, len(wt), BS):
        wb = wt[bi:bi+BS]
        bx = torch.stack([torch.tensor(((data[t-W+1:t+1]-mu)/sigma).T, dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh, _, _ = model(bx, None); sq = (bx - xh) ** 2
            sc.extend(sq.mean(2).max(1).values.cpu().numpy())
    return np.array(sc[:len(wt)])
normal_s = get_scores(normal_raw)
abnormal_s = get_scores(abnormal_raw)
r = eval_point_anomaly(model, thr, normal_s, abnormal_s)
all_results["PHM2024"] = r
log(f"  AUC={r['auc_late']:.4f} F1={r['f1']:.4f} 精确率={r['prec']:.4f} 召回率={r['rec']:.4f}")
del model; gc.collect(); torch.cuda.empty_cache()

# ============================================================
# 汇总
# ============================================================
log(f"\n{'='*80}")
log(f"=== 正式实验汇总（全量数据×多类型×统一8指标）===")
log(f"{'='*80}")
log(f"{'数据集':<12} {'配置':<12} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*85)
configs = {"DS01": "W60/EP300", "FD001": "W90/EP50", "FD004": "W90/EP50",
           "Petrobras": "W60/EP300", "PHM2024": "W90/EP50"}
for name in ["DS01", "FD001", "FD004", "Petrobras", "PHM2024"]:
    r = all_results.get(name, {})
    if "error" in r:
        log(f"  {name:<12} {r['error']}")
    else:
        cfg = configs.get(name, "?")
        log(f"  {name:<12} {cfg:<12} {r.get('auc_late',0):<10.4f} {r.get('auc_full',0):<10.4f} "
            f"{r.get('f1',0):<8.4f} {r.get('fpr',0):<8.4f} {r.get('fnr',0):<8.4f} "
            f"{r.get('acc',0):<8.4f} {r.get('n_early',0)}/{r.get('n_units',0)}")
# DS02引用5种子结果
log(f"  {'DS02':<12} {'W60/EP300':<12} {'0.986':<10} {'0.892':<10} {'0.878':<8} {'0.115':<8} {'0.180':<8} {'0.839':<8} {'4/4':<6} (5种子mean)")

# 检测延迟详情
log(f"\n=== 检测延迟各机组详情 ===")
for name in ["DS01", "FD001", "FD004"]:
    r = all_results.get(name, {})
    for d in r.get("unit_details", []):
        delay_str = f"提前{-d['delay']}" if d['delay'] and d['delay'] < 0 else f"延迟{d['delay']}" if d['delay'] else "未告警"
        log(f"  {name} u{d['unit']}: {delay_str}")

with open(f"{RES}/formal_experiment.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)
log(f"\n保存: {RES}/formal_experiment.json")
log("DONE")
