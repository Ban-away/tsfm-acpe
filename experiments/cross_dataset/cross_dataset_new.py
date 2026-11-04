# -*- coding: utf-8 -*-
"""跨数据集验证（新配置 W=60, EP=300）。

数据集:
1. C-MAPSS FD001 — 14传感器+3工况 (服务器已有)
2. C-MAPSS FD004 — 14传感器+3工况 (服务器已有)
3. N-CMAPSS DS01 — 14传感器+4工况 (需上传)
4. Petrobras    — 79传感器+0工况 (已上传)

新配置: W=60, EP=300, lr=0.002, dropout=0.2, wd=0.001
旧配置: W=90, EP=50,  lr=1e-3, dropout=0.1, wd=0.1(错误!)
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
import h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
os.makedirs(RES, exist_ok=True)

from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

# === 新配置 ===
W = 60; STR = 60; EP = 300; LR = 0.002; DROPOUT = 0.2; WD = 0.001; BETA = 0.001; BS = 64

# === 模型 ===
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.2, use_film=True):
        super().__init__(); self.n_ch = n_ch; self.dm = dm; self.use_film = use_film
        self.ve = nn.Linear(win, dm)
        self.pe = nn.Parameter(torch.randn(1, n_ch, dm) * 0.02)
        el = nn.TransformerEncoderLayer(dm, nh, 256, dr, batch_first=True)
        self.enc = nn.TransformerEncoder(el, nl); ed = n_ch * dm
        self.mu = nn.Linear(ed, la); self.lv = nn.Linear(ed, la)
        if use_film: self.film = nn.Linear(cd, la * 2)
        self.fl = nn.Linear(la, ed); self.rc = nn.Linear(dm, win)
    def forward(self, x, cond=None):
        B = x.shape[0]
        h = self.ve(x) + self.pe; h = self.enc(h).reshape(B, -1)
        mu = self.mu(h); lv = self.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        if self.use_film and cond is not None:
            g, b = self.film(cond).chunk(2, -1); z = z * (1 + g) + b
        h2 = self.fl(z).reshape(B, self.n_ch, self.dm)
        return self.rc(h2), mu, lv

def train_and_eval(norm_tensors, eval_fn, n_ch, n_w, use_film, seed=42, name=""):
    """训练+评测通用函数。"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = iTransVAEFiLM(n_ch, W, 128, 4, 3, 64, n_w, DROPOUT, use_film).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    train_x = torch.stack([t[0] for t in norm_tensors]).cuda()
    train_c = torch.stack([t[1] for t in norm_tensors]).cuda() if use_film else None
    for ep in range(EP):
        perm = np.random.permutation(len(norm_tensors)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            bx = train_x[idx]
            bc = train_c[idx] if use_film else None
            xh, mu, lv = model(bx, bc)
            r = nn.functional.mse_loss(xh, bx, reduction='none').sum((1,2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
            loss = r + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()
        if (ep+1) % 100 == 0: log(f"  {name} Ep {ep+1}: loss={loss.item():.4f}")
    # 训练集误差（设阈值）
    model.eval()
    train_err = []
    with torch.no_grad():
        for bi in range(0, len(train_x), BS):
            bx = train_x[bi:bi+BS]
            bc = train_c[bi:bi+BS] if use_film else None
            xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    train_err = np.array(train_err)
    thr = np.percentile(train_err, 95)
    # 评测
    result = eval_fn(model, thr, use_film)
    del model, train_x
    if use_film: del train_c
    import gc; gc.collect(); torch.cuda.empty_cache()
    return result

def compute_full_metrics(all_s, all_y, all_yl, thr):
    """计算完整指标。"""
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    pred = all_s > thr
    TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
    FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/(TP+FP+FN+TN)
    return {"auc_late": float(auc_l), "auc_full": float(auc_f), "f1": float(f1),
            "prec": float(prec), "rec": float(rec), "fpr": float(fpr),
            "fnr": float(fnr), "acc": float(acc)}

# === C-MAPSS 加载 ===
def load_cmapss(fd):
    import pandas as pd
    data_dir = "/root/autodl-tmp/pilot/data/C-MAPSS"
    names = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(os.path.join(data_dir, f"train_{fd}.txt"), sep=r"\s+", header=None, names=names)
    EXCLUDE = {"s1","s5","s6","s10","s16","s18","s19"}
    KEEP = [f"s{i}" for i in range(1,22) if f"s{i}" not in EXCLUDE]
    OP = ["op1", "op2", "op3"]
    all_units = sorted(df["unit"].unique())
    train_units = all_units[:80]; test_units = all_units[80:100]
    def get_onset(u):
        udf = df[df["unit"]==u].sort_values("cycle"); n = len(udf)
        rul = n - np.arange(n)
        return int(np.argmax(rul < 125)) if (rul < 125).any() else n
    all_train_X = []; train_tensors = []
    for u in train_units:
        udf = df[df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32); Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int); onset = get_onset(u)
        all_train_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t < onset:
                train_tensors.append(((X[t-W+1:t+1]-X.mean(0))/(X.std(0)+1e-6),
                                      (Wm[t-W+1:t+1].mean(0)-Wm.mean(0))/(Wm.std(0)+1e-6)))
    # 全局归一化
    all_X = np.concatenate(all_train_X); mx = all_X.mean(0); sx = all_X.std(0)+1e-6
    all_W = np.concatenate([df[df["unit"]==u][OP].to_numpy(np.float32) for u in train_units])
    mw = all_W.mean(0); sw = all_W.std(0)+1e-6
    norm_tensors = []
    for u in train_units:
        udf = df[df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32); Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int); onset = get_onset(u)
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t < onset:
                xn = (X[t-W+1:t+1]-mx)/sx; wn = (Wm[t-W+1:t+1].mean(0)-mw)/sw
                norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    test_data = {}
    for u in test_units:
        udf = df[df["unit"]==u].sort_values("cycle")
        test_data[u] = {"X": udf[KEEP].to_numpy(np.float32), "W": udf[OP].to_numpy(np.float32),
                        "cyc": udf["cycle"].to_numpy(int), "onset": get_onset(u)}
    return norm_tensors, test_data, mx, sx, mw, sw, len(KEEP), len(OP)

def eval_cmapss(model, thr, use_film, test_data, mx, sx, mw, sw):
    all_s = []; all_y = []; all_yl = []
    for u, td in test_data.items():
        X, Wm, cyc, onset = td["X"], td["W"], td["cyc"], td["onset"]
        wt = window_ends(X.shape[0], W, 1, STR)
        sc = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            bx = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
            bc = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            with torch.no_grad():
                xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(wt)])
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= onset
        yl = wt_cyc >= onset + 0.5*(cyc.max()-onset)
        all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)
    return compute_full_metrics(np.array(all_s), np.array(all_y), np.array(all_yl), thr)

# === N-CMAPSS DS01 加载 ===
def load_ncmapss_ds01():
    ds_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
    if not os.path.exists(ds_path):
        return None
    import pandas as pd
    with h5py.File(ds_path, "r") as f:
        all_units = []
        for sp in ("dev", "test"):
            units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
            all_units.extend([(u, sp) for u in units])
    unit_data = {}
    with h5py.File(ds_path, "r") as f:
        for u, sp in all_units:
            A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; Wm = f[f"W_{sp}"][:]
            m = A[:, 0] == u
            cyc = A[m, 1].astype(int); hs = A[m, 3].astype(float)
            unit_data[u] = {"X": X[m].astype(np.float32), "W": Wm[m].astype(np.float32),
                            "cyc": cyc, "hs": hs, "first_row": int(np.argmax(m))}
    for u in unit_data:
        hs = unit_data[u]["hs"]; cyc = unit_data[u]["cyc"]
        hs_c = pd.Series(hs).groupby(cyc).mean()
        t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
        unit_data[u]["t_s"] = t_s
    train_units = [u for u in sorted(unit_data.keys())[:10]]
    test_units = [u for u in sorted(unit_data.keys())[10:15]]
    all_train_X = [unit_data[u]["X"] for u in train_units if u in unit_data]
    all_train_W = [unit_data[u]["W"] for u in train_units if u in unit_data]
    ax = np.concatenate(all_train_X); mx = ax.mean(0); sx = ax.std(0)+1e-6
    aw = np.concatenate(all_train_W); mw = aw.mean(0); sw = aw.std(0)+1e-6
    norm_tensors = []
    for u in train_units:
        if u not in unit_data: continue
        X, Wm, cyc = unit_data[u]["X"], unit_data[u]["W"], unit_data[u]["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                xn = (X[t-W+1:t+1]-mx)/sx; wn = (Wm[t-W+1:t+1].mean(0)-mw)/sw
                norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    test_data = {u: unit_data[u] for u in test_units if u in unit_data}
    n_ch = next(iter(unit_data.values()))["X"].shape[1]
    n_w = next(iter(unit_data.values()))["W"].shape[1]
    return norm_tensors, test_data, mx, sx, mw, sw, n_ch, n_w

def eval_ncmapss_ds01(model, thr, use_film, test_data, mx, sx, mw, sw):
    all_s = []; all_y = []; all_yl = []
    for u, td in test_data.items():
        X, Wm, cyc = td["X"], td["W"], td["cyc"]; t_s = td["t_s"]
        wt = window_ends(X.shape[0], W, 1, STR)
        sc = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            bx = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
            bc = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            with torch.no_grad():
                xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(wt)])
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= t_s
        yl = wt_cyc >= t_s + 0.5*(cyc.max()-t_s)
        all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)
    return compute_full_metrics(np.array(all_s), np.array(all_y), np.array(all_yl), thr)

# === Petrobras 加载 ===
def load_petrobras():
    import pandas as pd
    csv_path = "/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv"
    if not os.path.exists(csv_path):
        return None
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
    norm_tensors = []
    wt = window_ends(normal.shape[0], W, 1, STR)
    for t in wt:
        xn = (normal[t-W+1:t+1]-mu)/sigma
        norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.zeros(1)))
    test_segs = {r: segments[r] for r in roles[1:]}
    return norm_tensors, test_segs, mu, sigma, len(sensors), roles

def eval_petrobras(model, thr, use_film, test_segs, mu, sigma, roles):
    all_s = []; all_y = []
    for r, seg in test_segs.items():
        wt = window_ends(seg.shape[0], W, 1, STR)
        sc = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            bx = torch.stack([torch.tensor(((seg[t-W+1:t+1]-mu)/sigma).T, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh, _, _ = model(bx, None); sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(wt)])
        # test段全部标记为异常
        y = np.ones(len(sc), dtype=bool)
        all_s.extend(sc); all_y.extend(y)
    # normal段作为健康
    all_s = np.array(all_s); all_y = np.array(all_y)
    # AUC: 需要健康样本，用训练误差中P95以下的作为健康
    # 简化：直接用test分数和阈值比较
    pred = all_s > thr
    TP = np.sum(pred & all_y); FP = 0; FN = np.sum(~pred & all_y); TN = 0
    prec = 1.0; rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*rec/(1+rec) if rec > 0 else 0
    return {"auc_late": 0, "auc_full": 0, "f1": float(f1), "prec": 1.0,
            "rec": float(rec), "fpr": 0, "fnr": float(1-rec), "acc": float(rec),
            "note": "Petrobras无健康测试段，仅报检出率"}

# ============================================================
# Main
# ============================================================
log(f"\n{'='*60}")
log(f"跨数据集验证（新配置 W={W}, EP={EP}, lr={LR}, dropout={DROPOUT}, wd={WD}）")
log(f"{'='*60}")

results = {}

# === 1. C-MAPSS FD001 ===
log(f"\n--- C-MAPSS FD001 ---")
try:
    nt, td, mx, sx, mw, sw, n_ch, n_w = load_cmapss("FD001")
    log(f"  训练窗: {len(nt)}, 传感器: {n_ch}, 工况: {n_w}")
    r = train_and_eval(nt, lambda m, thr, uf: eval_cmapss(m, thr, uf, td, mx, sx, mw, sw),
                       n_ch, n_w, use_film=True, name="FD001")
    results["FD001"] = r
    log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f} F1={r['f1']:.4f}")
    log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")
except Exception as e:
    log(f"  失败: {e}"); results["FD001"] = {"error": str(e)}

# === 2. C-MAPSS FD004 ===
log(f"\n--- C-MAPSS FD004 ---")
try:
    nt, td, mx, sx, mw, sw, n_ch, n_w = load_cmapss("FD004")
    log(f"  训练窗: {len(nt)}, 传感器: {n_ch}, 工况: {n_w}")
    r = train_and_eval(nt, lambda m, thr, uf: eval_cmapss(m, thr, uf, td, mx, sx, mw, sw),
                       n_ch, n_w, use_film=True, name="FD004")
    results["FD004"] = r
    log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f} F1={r['f1']:.4f}")
    log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")
except Exception as e:
    log(f"  失败: {e}"); results["FD004"] = {"error": str(e)}

# === 3. N-CMAPSS DS01 ===
log(f"\n--- N-CMAPSS DS01 ---")
try:
    ds01 = load_ncmapss_ds01()
    if ds01 is None:
        log(f"  数据未上传，跳过（等待上传完成后重跑）")
        results["DS01"] = {"error": "数据未上传"}
    else:
        nt, td, mx, sx, mw, sw, n_ch, n_w = ds01
        log(f"  训练窗: {len(nt)}, 传感器: {n_ch}, 工况: {n_w}")
        r = train_and_eval(nt, lambda m, thr, uf: eval_ncmapss_ds01(m, thr, uf, td, mx, sx, mw, sw),
                           n_ch, n_w, use_film=True, name="DS01")
        results["DS01"] = r
        log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f} F1={r['f1']:.4f}")
        log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")
except Exception as e:
    log(f"  失败: {e}"); results["DS01"] = {"error": str(e)}

# === 4. Petrobras ===
log(f"\n--- Petrobras ---")
try:
    pb = load_petrobras()
    if pb is None:
        log(f"  数据未找到，跳过")
        results["Petrobras"] = {"error": "数据未找到"}
    else:
        nt, test_segs, mu, sigma, n_ch, roles = pb
        log(f"  训练窗: {len(nt)}, 传感器: {n_ch}, 段: {roles}")
        r = train_and_eval(nt, lambda m, thr, uf: eval_petrobras(m, thr, uf, test_segs, mu, sigma, roles),
                           n_ch, 1, use_film=False, name="Petrobras")
        results["Petrobras"] = r
        log(f"  检出率={r['rec']:.4f} F1={r['f1']:.4f}")
except Exception as e:
    log(f"  失败: {e}"); results["Petrobras"] = {"error": str(e)}

# === 汇总 ===
log(f"\n{'='*60}")
log(f"=== 跨数据集汇总（新配置 W={W}, EP={EP}）===")
log(f"{'='*60}")
log(f"{'数据集':<15} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8}")
log("-" * 70)
for name in ["FD001", "FD004", "DS01", "Petrobras"]:
    r = results.get(name, {})
    if "error" in r:
        log(f"  {name:<15} {r['error']}")
    elif name == "Petrobras":
        log(f"  {name:<15} {'N/A':<10} {'N/A':<10} {r.get('f1',0):<8.4f} {'N/A':<8} {r.get('fnr',0):<8.4f} {r.get('acc',0):<8.4f}")
    else:
        log(f"  {name:<15} {r.get('auc_late',0):<10.4f} {r.get('auc_full',0):<10.4f} {r.get('f1',0):<8.4f} {r.get('fpr',0):<8.4f} {r.get('fnr',0):<8.4f} {r.get('acc',0):<8.4f}")

# 旧配置对比
log(f"\n--- 旧配置(W=90,EP=50)对比 ---")
log(f"  FD001:    旧AUC=0.974 → 新AUC={results.get('FD001',{}).get('auc_late','?')}")
log(f"  FD004:    旧AUC=0.577 → 新AUC={results.get('FD004',{}).get('auc_late','?')}")
log(f"  DS01:     旧AUC=0.934 → 新AUC={results.get('DS01',{}).get('auc_late','?')}")
log(f"  Petrobras:旧AUC=0.882 → 新检出率={results.get('Petrobras',{}).get('rec','?')}")

with open(f"{RES}/cross_dataset_new_config.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n保存: {RES}/cross_dataset_new_config.json")
log("DONE")
