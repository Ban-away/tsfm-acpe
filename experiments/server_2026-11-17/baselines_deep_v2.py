# -*- coding: utf-8 -*-
"""深度基线v2：MLP-AE + CNN-AE — 在N-CMAPSS DS02上。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=100; BS=64; LR=1e-3
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"] == u; idx = np.where(mask)[0]; n = len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]

def make_windows(units):
    windows=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W-1, len(X), STR):
            windows.append(X[t-W+1:t+1]); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

X_train, y_train = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
X_norm = X_train[y_train==0]
mx = X_norm.mean(axis=(0,1)); sx = X_norm.std(axis=(0,1))+1e-8
X_train_t = torch.tensor((X_norm-mx)/sx, dtype=torch.float32)
X_test_t = torch.tensor((X_test-mx)/sx, dtype=torch.float32)
log(f"Train: {X_train_t.shape}, Test: {X_test_t.shape}")

class MLP_AE(nn.Module):
    def __init__(self, dim, lat=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim,256),nn.ReLU(),nn.Linear(256,lat))
        self.dec = nn.Sequential(nn.Linear(lat,256),nn.ReLU(),nn.Linear(256,dim))
    def forward(self,x):
        B = x.shape[0]; flat = x.reshape(B,-1)
        return self.dec(self.enc(flat)).reshape(B, W, 14)

class CNN_AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(14,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,16,3,padding=1),nn.ReLU())
        self.dec = nn.Sequential(nn.Conv1d(16,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,14,3,padding=1))
    def forward(self,x):
        x = x.permute(0,2,1)
        return self.dec(self.enc(x)).permute(0,2,1)

def train_eval(name, model):
    model = model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(X_train_t)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; xb = X_train_t[idx].cuda()
            xh = model(xb); loss = nn.functional.l1_loss(xh, xb)
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1) % 25 == 0:
            log(f"  {name} Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(len(X_test_t)):
            xb = X_test_t[i:i+1].cuda()
            xh = model(xb)
            scores.append(float(((xb-xh)**2).mean().item()))
    scores = np.array(scores)
    thr = np.percentile(scores[y_test==0], 99)
    pred = (scores > thr).astype(int)
    pr = average_precision_score(y_test, scores); auc = roc_auc_score(y_test, scores)
    f1 = f1_score(y_test, pred, zero_division=0)
    prec = precision_score(y_test, pred, zero_division=0)
    rec = recall_score(y_test, pred, zero_division=0)
    fpr = float(np.mean(scores[y_test==0] > thr))
    score = (f1+pr+auc+prec+(1-fpr))/5
    log(f"  {name}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    return {"method":name,"f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),
            "precision":round(prec,4),"recall":round(rec,4),"fpr":round(fpr,4),"score":round(score,4)}

results = {}
log("=== 深度基线v2 ===")
results["mlp_ae"] = train_eval("MLP-AE", MLP_AE(W*14))
results["cnn_ae"] = train_eval("CNN-AE", CNN_AE())
with open(f"{OUT}/baselines_deep_ncmapss.json","w") as f: json.dump(results,f,indent=2)
log("Done.")
