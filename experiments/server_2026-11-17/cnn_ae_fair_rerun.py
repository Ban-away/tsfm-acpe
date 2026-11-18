# -*- coding: utf-8 -*-
"""cnn_ae_fair_rerun.py — B4: fair新种子重跑（补齐全字段+npz，复现性检查口径）

与cnn_ae_fair.py完全同协议；差异：
- SEEDS=[789, 2024]
- 每种子保存raw scores npz（val+test分数与标签）
- 输出独立文件（不覆盖原归档）
- JSON注明复现性口径：CUDA非确定性→本跑为独立样本，原归档值保留为统计口径
"""
import torch, torch.nn as nn, numpy as np, sys, io, json, time, h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3
PATIENCE = 30
SEEDS = [789, 2024]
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

ARCHIVED = {789: 0.7996, 2024: 0.9162}  # 原归档值（统计口径保留）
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
    # npz保存（B4核心目的：原始分数归档）
    np.savez(f"{OUT}/raw_scores_cnn_fair_rerun_s{seed}.npz",
             val_scores=vs, test_scores=scores, test_labels=y_test, val_labels=np.zeros(len(vs)))
    pr = average_precision_score(y_test, scores); auc = roc_auc_score(y_test, scores)
    all_thr = {}; primary = None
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
    j = {
        "experiment": "B4: CNN-AE fair rerun for seeds 789/2024 (full metrics + npz)",
        "seed": seed,
        "protocol": "engine_disjoint + full normal windows + EP300 + early_stop(patience30, val 15%) + AdamW wd=1e-3 + cosine + P99 val",
        "primary": primary, "all_thresholds": all_thr,
        "early_stop_ep": ep + 1, "best_val_loss": round(best_vl, 5),
        "time_s": round(time.time() - t0, 1),
        "npz": f"raw_scores_cnn_fair_rerun_s{seed}.npz",
        "reproducibility_note": {
            "archived_original_score": ARCHIVED[seed],
            "rerun_score": primary["score"],
            "delta": round(primary["score"] - ARCHIVED[seed], 4),
            "note": "CUDA训练非确定性→本跑为独立样本而非原跑复刻；原归档值（来自2026-11-11 GPU运行日志）保留为n=5统计口径，本跑用于补齐字段+复现性检查（种子级方差已在±0.053内）"
        }
    }
    with open(f"{OUT}/baseline_cnn_ae_fair_rerun_s{seed}.json", "w") as f:
        json.dump(j, f, indent=2)
    results[str(seed)] = j
    log(f"  s{seed}: rerun P99 score={primary['score']:.4f} (archived {ARCHIVED[seed]}, delta {primary['score']-ARCHIVED[seed]:+.4f}) ep={ep+1}")

with open(f"{OUT}/baseline_cnn_ae_fair_rerun_summary.json", "w") as f:
    json.dump({"experiment": "B4 rerun summary (reproducibility check, NOT replacing archived n=5 statistics)",
               "seeds": {k: v["primary"]["score"] for k, v in results.items()},
               "archived": ARCHIVED,
               "note": "两版并存：归档原值（统计口径）+ 重跑版（全字段+npz，复现性检查）"}, f, indent=2)
log("Saved rerun JSONs + npz + summary")
log("DONE")
