# -*- coding: utf-8 -*-
"""G5 UCI525 CNN-AE 同协议深度基线（g5audit §4 固定协议，t8）。
数据/构窗/划分/归一化/传感器选择/子采样：与 clean_runner_film uci525_noco 逐行一致；
架构：cnn_ae_fair.py 2层conv encoder-decoder（from scratch）；
训练：EP300/BS64/AdamW(lr1e-3,wd1e-3)/cosine/早停patience30(验证15%口径由划分自带)；
评分：逐元素平方误差时间均值→通道max；阈值：验证P99固定；指标：G5-CPU-v1 同式。
用法: python g5_uci525_cnnae.py --seed 42 --gpu 1 --out-dir <G5目录> [--tag ...]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, glob, argparse
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--gpu", type=str, default="1")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--out-dir", type=str, required=True)
args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
TAG = args.tag or f"g5_uci525_cnnae_s{args.seed}"
OD = args.out_dir
for sub in ["configs", "logs", "checkpoints", "raw_scores", "per_seed"]:
    os.makedirs(f"{OD}/{sub}", exist_ok=True)

W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3; PATIENCE = 30
PCTS = [80, 85, 90, 93, 95, 97, 99]; PRIMARY_PCT = 99
T_START = time.time()

# ===== 数据（与 clean_runner_film.load_uci525_noco 逐行一致）=====
files = sorted(glob.glob("/root/autodl-tmp/data/gt_industrial/uci525/gt_201*.csv"))
dfs = [pd.read_csv(f) for f in files]; df = pd.concat(dfs, ignore_index=True)
co = df["CO"].values; co_thr = np.percentile(co, 95); labels_full = (co > co_thr).astype(int)
cond_cols = ["AT", "AP", "AH"]
cols = [c for c in df.columns if c not in ["CO", "NOX"] + cond_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]
groups = {}
for i, f in enumerate(files):
    n0 = sum(len(d) for d in dfs[:i]); n1 = n0 + len(dfs[i])
    Xg = np.nan_to_num(df[cols].values[n0:n1].astype(np.float32))
    Cg = np.nan_to_num(df[cond_cols].values[n0:n1].astype(np.float32))
    groups[os.path.basename(f)] = (Xg, labels_full[n0:n1], Cg)
n_feat = len(cols); N_S = min(n_feat, 14)
log(f"UCI525 no-CO: n_feat={n_feat} N_S={N_S} sensors={cols}")

def build_windows(Xg, yg, Cg):
    ws, ls, cs = [], [], []
    for t in range(W - 1, len(Xg), STR):
        ws.append(Xg[t - W + 1:t + 1].T)
        ls.append(1 if yg[t - W + 1:t + 1].sum() > 0 else 0)   # any-in-window
        cs.append(Cg[t - W + 1:t + 1].mean(0))
    return ws, ls, cs

all_group_windows = {}
for gname, (Xg, yg, Cg) in groups.items():
    ws, ls, cs = build_windows(Xg, yg, Cg)
    if len(ws) > 0: all_group_windows[gname] = (ws, ls, cs)
gnames = list(all_group_windows.keys())
items = [it for g in gnames for it in zip(*all_group_windows[g])]
n = len(items); i1, i2 = int(n * 0.60), int(n * 0.75)
tr_w = [it for it in items[:i1] if it[1] == 0]
va_w = [it for it in items[i1:i2] if it[1] == 0]
te_w = items[i2:]
if len(tr_w) > 2500: tr_w = [tr_w[i] for i in np.random.RandomState(args.seed).choice(len(tr_w), 2500, replace=False)]
if len(va_w) > 1000: va_w = [va_w[i] for i in np.random.RandomState(args.seed + 1).choice(len(va_w), 1000, replace=False)]
log(f"Split temporal_60_15_25: train={len(tr_w)} val={len(va_w)} test={len(te_w)} anom={sum(it[1] for it in te_w)}")

tr_arr = np.array([it[0] for it in tr_w])
keep = np.argsort(tr_arr.var(axis=(0, 2)))[-N_S:] if n_feat > N_S else np.arange(n_feat)
sel = lambda w: w[keep]
tr_sel = np.array([sel(it[0]) for it in tr_w])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6
def tensors(items):
    return [(torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32), l) for w, l, c in items]
train_t = tensors(tr_w); val_t = tensors(va_w); test_t = tensors(te_w)
test_labels = np.array([it[1] for it in te_w])
X_train = torch.stack([t[0] for t in train_t]); X_val = torch.stack([t[0] for t in val_t]); X_test = torch.stack([t[0] for t in test_t])

# ===== 与 FiLM/CPU 基线 npz 交叉核对（协议复刻验证）=====
ref_npz = f"/root/autodl-tmp/logs_results/g5_cpu_baselines/uci525_noco_s42_pca.npz"
if os.path.exists(ref_npz):
    z = np.load(ref_npz)
    assert len(z["y"]) == len(test_labels) and np.array_equal(z["y"], test_labels), "测试标签与G5-CPU-v1不一致"
    log(f"交叉核对PASS: test窗数={len(test_labels)} 标签与G5-CPU-v1一致")

def late_labels(test_labels):
    yl = np.zeros(len(test_labels), bool); _in = False; _st = 0
    for _i in range(len(test_labels) + 1):
        if _i < len(test_labels) and test_labels[_i] == 1:
            if not _in: _st = _i; _in = True
        else:
            if _in: _mid = _st + (_i - _st) // 2; yl[_mid:_i] = True; _in = False
    return yl
yl = late_labels(test_labels)

# ===== CNN-AE（cnn_ae_fair 架构，通道数适配）=====
class CNN_AE(nn.Module):
    def __init__(self, n_ch):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 16, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, n_ch, 3, padding=1))
    def forward(self, x):
        # x: (B, C, W)（本脚本窗口布局为通道优先，与clean_runner_film一致）
        return self.dec(self.enc(x))

torch.manual_seed(args.seed); np.random.seed(args.seed)
model = CNN_AE(N_S).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

def val_loss():
    model.eval(); tot = 0.0; nn_ = 0
    with torch.no_grad():
        for i in range(0, len(X_val), BS):
            xb = X_val[i:i + BS].cuda(); xh = model(xb)
            tot += float(nn.functional.l1_loss(xh, xb).item()) * len(xb); nn_ += len(xb)
    return tot / nn_

best_vl, best_state, bad = float("inf"), None, 0
loss_curve = []
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(X_train)); model.train()
    ep_loss = 0.0
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi + BS]; xb = X_train[idx].cuda()
        xh = model(xb); loss = nn.functional.l1_loss(xh, xb)
        opt.zero_grad(); loss.backward(); opt.step()
        ep_loss += float(loss.item()) * len(idx)
    sch.step(); loss_curve.append(ep_loss / len(perm))
    if (ep + 1) % 10 == 0:
        vl = val_loss()
        if vl < best_vl:
            best_vl = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 10
            if bad >= PATIENCE:
                log(f"early stop @Ep{ep+1} (best val={best_vl:.4f})"); break
    if (ep + 1) % 50 == 0: log(f"Ep{ep+1} loss={loss_curve[-1]:.4f} ({time.time()-t0:.0f}s)")
if best_state is not None: model.load_state_dict(best_state)
TRAIN_SECONDS = time.time() - t0
model.eval()

def score_set(T):
    sq_list = []
    with torch.no_grad():
        for i in range(0, len(T), 256):
            xb = T[i:i + 256].cuda(); xh = model(xb)
            sq_list.append(((xb - xh) ** 2).cpu().numpy())
    sq = np.concatenate(sq_list)
    return sq.mean(axis=2).max(axis=1), sq.mean(axis=2)   # max聚合 + 逐通道
vs, _ = score_set(X_val); scores, scores_ch = score_set(X_test)

pr = average_precision_score(test_labels, scores); auc = roc_auc_score(test_labels, scores)
auc_late = roc_auc_score(yl, scores) if (yl.sum() > 0 and (~yl).sum() > 0) else 0.0
all_thr = {}; primary = None
for pv in PCTS:
    thr = float(np.percentile(vs, pv)); pred = (scores > thr).astype(int)
    f1 = f1_score(test_labels, pred, zero_division=0); prec = precision_score(test_labels, pred, zero_division=0)
    rec = recall_score(test_labels, pred, zero_division=0)
    fpr = float(np.mean(scores[test_labels == 0] > thr)) if (test_labels == 0).sum() > 0 else 0.0
    s = (f1 + pr + auc + prec + (1 - fpr)) / 5; s_late = (f1 + pr + auc_late + prec + (1 - fpr)) / 5
    all_thr[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4), "recall": round(float(rec), 4),
                         "fpr": round(fpr, 4), "score": round(float(s), 4), "paper5_full_late": round(float(s_late), 4), "threshold_value": thr}
    if pv == PRIMARY_PCT:
        primary = {"f1": round(float(f1), 4), "pr_auc": round(float(pr), 4), "auc": round(float(auc), 4), "auc_late": round(float(auc_late), 4),
                   "precision": round(float(prec), 4), "recall": round(float(rec), 4), "fpr": round(fpr, 4),
                   "score": round(float(s), 4), "paper5_full_late": round(float(s_late), 4),
                   "agg": "max", "threshold": f"P{PRIMARY_PCT}(fixed)", "threshold_value": thr}

import subprocess
commit = subprocess.run(["git", "-C", "/root/autodl-tmp/code", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
cfg = {"dataset": "uci525_noco", "method": "CNN-AE", "seed": args.seed, "W": W, "STR": STR, "EP": EP, "BS": BS,
       "LR": LR, "WD": WD, "PATIENCE": PATIENCE, "n_sensors": N_S, "sensors": [cols[k] for k in keep],
       "split": "temporal_60_15_25", "normalization": "train_only", "train_cap": 2500, "val_cap": 1000,
       "labels": "pseudo_label_CO_gt_P95 (any-in-window)", "agg": "max", "threshold_rule": "fixed P99",
       "architecture": "2-layer conv encoder-decoder (cnn_ae_fair), from scratch",
       "train_windows": len(tr_w), "val_windows": len(va_w), "test_windows": len(te_w),
       "commit": commit, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
       "start_time": T_START, "train_seconds": TRAIN_SECONDS, "early_stop_ep": ep + 1, "best_val_loss": best_vl}
json.dump(cfg, open(f"{OD}/configs/{TAG}.json", "w"), indent=2, default=str)
torch.save(model.state_dict(), f"{OD}/checkpoints/{TAG}.pt")
np.savez(f"{OD}/raw_scores/{TAG}.npz", scores=scores, scores_ch=scores_ch, y=test_labels, yl=yl, val_scores=vs)
per_seed = {"arm": TAG, "seed": args.seed, "dataset": "uci525_noco", "method": "CNN-AE",
            "primary": primary, "threshold_free": {"pr_auc": round(float(pr), 4), "auc": round(float(auc), 4), "auc_late": round(float(auc_late), 4)},
            "all_thresholds": all_thr, "converged": True, "train_seconds": TRAIN_SECONDS,
            "early_stop_ep": ep + 1, "best_val_loss": round(float(best_vl), 5), "loss_curve": loss_curve,
            "config_path": f"{OD}/configs/{TAG}.json", "raw_score_path": f"{OD}/raw_scores/{TAG}.npz",
            "checkpoint_path": f"{OD}/checkpoints/{TAG}.pt"}
json.dump(per_seed, open(f"{OD}/per_seed/{TAG}.json", "w"), indent=2, default=str)
log(f"P99 full={primary['score']:.4f} late={primary['paper5_full_late']:.4f} F1={primary['f1']:.4f} AUC={auc:.4f} PR={pr:.4f} (ep={ep+1}, {TRAIN_SECONDS:.0f}s)")
log("DONE")
