# -*- coding: utf-8 -*-
"""cnn_ae_fair.py — A1审查建议：CNN-AE同协议公平对照（3种子+早停+正则+验证集阈值）

对齐主线协议：
- 发动机不相交划分（TRAIN_UNITS=[2,5,10,16,18] / TEST_UNITS=[11,14,15,20]）
- W=60 STR=60，标签=寿命后30%（窗口多数点）
- 全量训练窗口（与主线C0一致，无采样）
- 新增（旧cnn_ae_full.py缺失的公平条件）：
  1. torch.manual_seed 3种子（42/123/456）
  2. 训练域内验证集（15%正常窗口，时序后段）→ 早停（patience=30，恢复最优checkpoint）
  3. weight_decay=1e-3 + cosine调度（对齐主线Chronos-FRD的正则配置）
  4. 阈值=验证正常分数P99（对齐主线E3口径）；同时报告全阈值表
"""
import torch, torch.nn as nn, numpy as np, sys, io, json, time, h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3
PATIENCE = 30
SEEDS = [42, 123, 456]
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:, 0].astype(int), "cycle": A[:, 1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"] == u; idx = np.where(mask)[0]; n = len(idx)
    df.iloc[idx[int(n * 0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]

def make_windows(units):
    windows, labels = [], []
    for u in units:
        ud = df[df["unit"] == u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W - 1, len(X), STR):
            if t + 1 < len(ud) and ud["cycle"][t + 1] < 3: continue
            windows.append(X[t - W + 1:t + 1]); labels.append(1 if y[t - W + 1:t + 1].sum() > W // 2 else 0)
    return np.array(windows), np.array(labels)

X_tr_all, y_tr_all = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
# 训练域正常窗口，时序后15%作验证（早停+阈值标定）
X_norm = X_tr_all[y_tr_all == 0]
n_val = int(len(X_norm) * 0.15)
X_val = X_norm[-n_val:]; X_train = X_norm[:-n_val]
mx = X_train.mean(axis=(0, 1)); sx = X_train.std(axis=(0, 1)) + 1e-8
log(f"Train(norm)={len(X_train)} Val(norm)={len(X_val)} Test={len(X_test)} (anomaly={int(y_test.sum())})")

X_train_t = torch.tensor((X_train - mx) / sx, dtype=torch.float32)
X_val_t = torch.tensor((X_val - mx) / sx, dtype=torch.float32)
X_test_t = torch.tensor((X_test - mx) / sx, dtype=torch.float32)

class CNN_AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(14, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 16, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 14, 3, padding=1))
    def forward(self, x):
        x = x.permute(0, 2, 1)
        return self.dec(self.enc(x)).permute(0, 2, 1)

def val_loss(model):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(X_val_t), BS):
            xb = X_val_t[i:i + BS].cuda()
            xh = model(xb); tot += float(nn.functional.l1_loss(xh, xb).item()) * len(xb); n += len(xb)
    return tot / n

results = {}
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = CNN_AE().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    best_vl, best_state, bad, t0 = float('inf'), None, 0, time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(X_train_t)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi + BS]; xb = X_train_t[idx].cuda()
            xh = model(xb); loss = nn.functional.l1_loss(xh, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
        if (ep + 1) % 10 == 0:
            vl = val_loss(model)
            if vl < best_vl:
                best_vl = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}; bad = 0
            else:
                bad += 10
                if bad >= PATIENCE:
                    log(f"  s{seed}: early stop @Ep{ep+1} (best val={best_vl:.4f})")
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    def score_set(T):
        out = []
        with torch.no_grad():
            for i in range(0, len(T), 256):
                xb = T[i:i + 256].cuda()
                xh = model(xb)
                out += list(((xb - xh) ** 2).mean(dim=(1, 2)).cpu().numpy())
        return np.array(out)
    vs = score_set(X_val_t); scores = score_set(X_test_t)
    pr = average_precision_score(y_test, scores); auc = roc_auc_score(y_test, scores)
    all_thr = {}
    primary = None
    for pv in [80, 85, 90, 93, 95, 97, 99]:
        thr = np.percentile(vs, pv)
        pred = (scores > thr).astype(int)
        f1 = f1_score(y_test, pred, zero_division=0); prec = precision_score(y_test, pred, zero_division=0)
        rec = recall_score(y_test, pred, zero_division=0)
        fpr = float(np.mean(scores[y_test == 0] > thr)) if (y_test == 0).sum() > 0 else 0
        s = (f1 + pr + auc + prec + (1 - fpr)) / 5
        all_thr[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4),
                             "recall": round(float(rec), 4), "fpr": round(fpr, 4), "score": round(float(s), 4)}
        if pv == 99:
            primary = {"f1": round(float(f1), 4), "pr_auc": round(float(pr), 4), "auc": round(float(auc), 4),
                       "precision": round(float(prec), 4), "f1_recall": round(float(rec), 4), "fpr": round(fpr, 4),
                       "score": round(float(s), 4), "threshold": "P99 (validation percentile)"}
    results[str(seed)] = {"primary": primary, "all_thresholds": all_thr,
                          "early_stop_ep": ep + 1, "best_val_loss": round(best_vl, 5),
                          "time_s": round(time.time() - t0, 1)}
    log(f"  s{seed}: P99 score={primary['score']:.4f} F1={primary['f1']:.4f} AUC={auc:.4f} PR={pr:.4f} (ep={ep+1})")

scores_arr = [results[s]["primary"]["score"] for s in results]
f1s = [results[s]["primary"]["f1"] for s in results]
aucs = [results[s]["primary"]["auc"] for s in results]
summary = {
    "experiment": "A1 review recommendation: CNN-AE same-protocol fair comparison",
    "method": "CNN-AE (2-layer conv encoder-decoder, from scratch)",
    "protocol": {
        "split": "engine_disjoint (TRAIN=[2,5,10,16,18] TEST=[11,14,15,20])",
        "training": "full normal windows + EP300 + AdamW(wd=1e-3) + cosine + early stop(patience=30, val 15%)",
        "threshold": "P99 validation percentile (aligned with mainline E3)",
        "vs_old_full_run": "旧0.7769无种子/无早停/无正则/无验证集；本版为公平条件"
    },
    "seeds": results,
    "n_seeds": len(SEEDS),
    "unified_score_mean": round(float(np.mean(scores_arr)), 4),
    "unified_score_std": round(float(np.std(scores_arr)), 4),
    "f1_mean": round(float(np.mean(f1s)), 4),
    "auc_mean": round(float(np.mean(aucs)), 4),
    "comparison": {"mainline_chronos_frd": 0.9052, "cnn_ae_5000w_ep100_old": 0.866, "cnn_ae_full_raw_old": 0.7769}
}
with open(f"{OUT}/baseline_cnn_ae_fair_ncmapss.json", "w") as f:
    json.dump(summary, f, indent=2)
log(f"\nCNN-AE fair: {np.mean(scores_arr):.4f} ± {np.std(scores_arr):.4f} (n=3, P99)")
log("Saved: baseline_cnn_ae_fair_ncmapss.json")
log("DONE")
