# -*- coding: utf-8 -*-
"""deep_baselines_fair.py — C1: MLP-AE / LSTM-AE同协议公平对照（3种子）

协议与cnn_ae_fair.py完全一致（engine_disjoint + 全量正常窗 + EP300 + 早停 + AdamW + cosine + P99 val）
架构：--arch mlp_ae 或 lstm_ae（从零训练，与CNN-AE同条件）
"""
import torch, torch.nn as nn, numpy as np, sys, io, json, time, h5py, pandas as pd, argparse
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--arch", type=str, required=True, choices=["mlp_ae", "lstm_ae", "lstm_vae"])
parser.add_argument("--seeds", type=str, default="42,123,456")
args = parser.parse_args()
SEEDS = [int(s) for s in args.seeds.split(",")]
ARCH = args.arch

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W = 60; STR = 60; EP = 300; BS = 64; LR = 1e-3; WD = 1e-3
PATIENCE = 30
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
log(f"[{ARCH}] Train(norm)={len(X_train)} Val(norm)={len(X_val)} Test={len(X_test)} (anomaly={int(y_test.sum())})")

X_train_t = torch.tensor((X_train - mx) / sx, dtype=torch.float32)
X_val_t = torch.tensor((X_val - mx) / sx, dtype=torch.float32)
X_test_t = torch.tensor((X_test - mx) / sx, dtype=torch.float32)

D_IN = W * 14  # 840

class MLP_AE(nn.Module):
    def __init__(self, d=D_IN, lat=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, lat))
        self.dec = nn.Sequential(nn.Linear(lat, 128), nn.ReLU(),
                                 nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, d))
    def forward(self, x):  # x: (B, W, 14)
        B = x.shape[0]
        z = self.enc(x.reshape(B, -1))
        return self.dec(z).reshape(B, W, 14)

class LSTM_VAE(nn.Module):
    """LSTM-VAE：架构自带VAE目标（L1 + 0.001*KL，β对齐主线）；其余训练协议同fair"""
    def __init__(self, ns=14, hid=64, lat=32):
        super().__init__()
        self.enc = nn.LSTM(ns, hid, batch_first=True)
        self.to_mu = nn.Linear(hid, lat); self.to_lv = nn.Linear(hid, lat)
        self.from_lat = nn.Linear(lat, hid)
        self.dec = nn.LSTM(hid, ns, batch_first=True)
    def forward(self, x):  # x: (B, W, 14) -> (recon, mu, lv)
        _, (h, _) = self.enc(x)
        mu = self.to_mu(h[-1]); lv = self.to_lv(h[-1])
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
        hdec = self.from_lat(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        out, _ = self.dec(hdec)
        return out, mu, lv

class LSTM_AE(nn.Module):
    def __init__(self, ns=14, hid=64, lat=32):
        super().__init__()
        self.enc = nn.LSTM(ns, hid, batch_first=True)
        self.to_lat = nn.Linear(hid, lat)
        self.from_lat = nn.Linear(lat, hid)
        self.dec = nn.LSTM(hid, ns, batch_first=True)
    def forward(self, x):  # x: (B, W, 14)
        _, (h, _) = self.enc(x)
        z = self.to_lat(h[-1])
        hdec = self.from_lat(z).unsqueeze(1).repeat(1, x.shape[1], 1)
        out, _ = self.dec(hdec)
        return out

def build_model():
    if ARCH == "mlp_ae":
        return MLP_AE().cuda()
    if ARCH == "lstm_vae":
        return LSTM_VAE().cuda()
    return LSTM_AE().cuda()

def val_loss(model):
    model.eval(); tot = 0.0; n = 0
    with torch.no_grad():
        for i in range(0, len(X_val_t), BS):
            xb = X_val_t[i:i + BS].cuda()
            if ARCH == "lstm_vae":
                xh, _, _ = model(xb)
            else:
                xh = model(xb)
            tot += float(nn.functional.l1_loss(xh, xb).item()) * len(xb); n += len(xb)
    return tot / n

results = {}
for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    best_vl, best_state, bad, t0 = float('inf'), None, 0, time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(X_train_t)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi + BS]; xb = X_train_t[idx].cuda()
            if ARCH == "lstm_vae":
                xh, mu, lv = model(xb)
                loss = nn.functional.l1_loss(xh, xb) + 0.001 * (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean())
            else:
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
                if ARCH == "lstm_vae":
                    xh, _, _ = model(xb)
                else:
                    xh = model(xb)
                out += list(((xb - xh) ** 2).mean(dim=(1, 2)).cpu().numpy())
        return np.array(out)
    vs = score_set(X_val_t); scores = score_set(X_test_t)
    np.savez(f"{OUT}/raw_scores_{ARCH}_fair_s{seed}.npz",
             val_scores=vs, test_scores=scores, test_labels=y_test)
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
    results[str(seed)] = {"primary": primary, "all_thresholds": all_thr,
                          "early_stop_ep": ep + 1, "best_val_loss": round(best_vl, 5),
                          "time_s": round(time.time() - t0, 1),
                          "npz": f"raw_scores_{ARCH}_fair_s{seed}.npz"}
    log(f"  s{seed}: P99 score={primary['score']:.4f} F1={primary['f1']:.4f} AUC={auc:.4f} PR={pr:.4f} (ep={ep+1})")

scores_arr = [results[s]["primary"]["score"] for s in results]
n_params = sum(p.numel() for p in build_model().parameters())
summary = {
    "experiment": f"C1: {ARCH} same-protocol fair comparison (3 seeds)",
    "method": f"{ARCH} (from scratch, {n_params} params)",
    "protocol": {
        "split": "engine_disjoint (TRAIN=[2,5,10,16,18] TEST=[11,14,15,20])",
        "training": "full normal windows + EP300 + AdamW(wd=1e-3) + cosine + early stop(patience=30, val 15%)",
        "threshold": "P99 validation percentile"
    },
    "seeds": results, "n_seeds": len(SEEDS),
    "unified_score_mean": round(float(np.mean(scores_arr)), 4),
    "unified_score_std": round(float(np.std(scores_arr)), 4),
    "n_params": n_params,
    "comparison": {"mainline_chronos_frd_n5": 0.9221, "cnn_ae_fair_n5": 0.8420}
}
with open(f"{OUT}/baseline_{ARCH}_fair_ncmapss.json", "w") as f:
    json.dump(summary, f, indent=2)
log(f"\n{ARCH} fair: {np.mean(scores_arr):.4f} ± {np.std(scores_arr):.4f} (n={len(SEEDS)}, P99)")
log(f"Saved: baseline_{ARCH}_fair_ncmapss.json")
log("DONE")
