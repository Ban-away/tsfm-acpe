# -*- coding: utf-8 -*-
"""补充实验v2：LSTM-AE/VAE(修复) + MOMENT(修复x_enc=)。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd, argparse
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True)
args = parser.parse_args()

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=50; BS=64; LR=1e-3; BETA=0.001
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"]==u; idx = np.where(mask)[0]; n=len(idx)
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
if len(X_train_t) > 5000:
    import random; random.seed(42)
    idx = random.sample(range(len(X_train_t)), 5000)
    X_train_t = X_train_t[idx]
log(f"=== {args.task} === Train:{len(X_train_t)} Test:{len(X_test_t)}")

def eval_scores(name, scores, y_true):
    thr = np.percentile(scores[y_true==0], 99)
    pred = (scores > thr).astype(int)
    pr = average_precision_score(y_true, scores); auc = roc_auc_score(y_true, scores)
    f1 = f1_score(y_true, pred, zero_division=0)
    prec = precision_score(y_true, pred, zero_division=0)
    fpr = float(np.mean(scores[y_true==0] > thr))
    score = (f1+pr+auc+prec+(1-fpr))/5
    log(f"  {name}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    return {"method":name,"f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"score":round(score,4)}

if args.task in ("lstm_ae", "lstm_vae"):
    use_vae = (args.task == "lstm_vae")
    # 修复版LSTM-AE: encoder输出直接作为decoder输入
    class LSTMModel(nn.Module):
        def __init__(self, use_vae=False):
            super().__init__()
            self.use_vae = use_vae
            self.enc = nn.LSTM(14, 64, batch_first=True)
            if use_vae:
                self.to_mu = nn.Linear(64, 32); self.to_lv = nn.Linear(64, 32)
                self.from_lat = nn.Linear(32, 64)
            self.dec = nn.LSTM(64, 14, batch_first=True)
        def forward(self, x):
            out_enc, _ = self.enc(x)  # (B, W, 64) — encoder输出
            if self.use_vae:
                # 用最后一个时间步的hidden state做VAE
                h = out_enc[:, -1, :]  # (B, 64)
                mu = self.to_mu(h); lv = self.to_lv(h)
                z = mu + torch.exp(0.5*lv)*torch.randn_like(lv)
                h_dec = self.from_lat(z)  # (B, 64)
                # 用h_dec扩展到整个窗口作为decoder输入
                dec_input = h_dec.unsqueeze(1).expand(-1, x.shape[1], -1)
            else:
                mu = None; lv = None
                dec_input = out_enc  # 直接用encoder输出
            out, _ = self.dec(dec_input)  # (B, W, 14)
            return out, mu, lv
    model = LSTMModel(use_vae).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(X_train_t)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; xb = X_train_t[idx].cuda()
            xh, mu, lv = model(xb)
            loss = nn.functional.l1_loss(xh, xb)
            if use_vae and mu is not None:
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = loss + 0.001*kl
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(len(X_test_t)):
            xb = X_test_t[i:i+1].cuda()
            xh, _, _ = model(xb)
            scores.append(float(((xb-xh)**2).mean().item()))
    scores = np.array(scores)
    result = eval_scores(args.task, scores, y_test)
    with open(f"{OUT}/baseline_{args.task}_ncmapss.json","w") as f: json.dump(result,f,indent=2)

elif args.task == "moment":
    from momentfm import MOMENTPipeline
    log("Loading MOMENT...")
    moment_model = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
    moment_model.eval()
    # 测试API: 需要x_enc=关键字参数
    test_x = torch.randn(2, 1, W).cuda()
    test_mask = torch.ones(2, W).cuda()
    test_out = moment_model(x_enc=test_x, input_mask=test_mask)
    if hasattr(test_out, 'last_hidden_state'):
        D_M = test_out.last_hidden_state.shape[-1]
    elif isinstance(test_out, tuple):
        D_M = test_out[0].shape[-1]
    elif hasattr(test_out, '__getitem__'):
        D_M = test_out[0].shape[-1] if hasattr(test_out[0], 'shape') else 256
    else:
        D_M = 256
    log(f"MOMENT D_M={D_M}")
    # 检测头
    N_S = 14; LATENT = 64
    class Head(nn.Module):
        def __init__(self, ns, dm, w, lat):
            super().__init__(); e=ns*dm
            self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
            self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w); self.ns=ns; self.dm=dm
        def forward(self, h):
            B=h.shape[0]//self.ns
            p=h.reshape(B,self.ns,self.dm)
            f=p.reshape(B,-1); mu=self.to_mu(f); lv=self.to_lv(f)
            z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
            return self.re(self.fl(z).reshape(B,self.ns,self.dm)),mu,lv
    head = Head(N_S, D_M, W, LATENT).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=0.001)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    t0 = time.time()
    train_ctx = [X_train_t[i].T for i in range(len(X_train_t))]  # (14, 60)
    for ep in range(EP):
        perm = np.random.permutation(len(train_ctx)); head.train()
        for bi in range(0, len(perm), 8):  # BS=8 for MOMENT
            idx = perm[bi:bi+8]; B = len(idx)
            ctxs = torch.stack([train_ctx[i] for i in idx]).cuda()  # (B, 14, 60)
            flat = ctxs.reshape(B*N_S, 1, W)
            mask = torch.ones(B*N_S, W).cuda()
            with torch.no_grad():
                out = moment_model(x_enc=flat, input_mask=mask)
            h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
            h = h.mean(1).reshape(B, N_S, D_M)
            with torch.enable_grad():
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum((1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = r + BETA*kl
                if torch.isnan(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
        sch.step(); torch.cuda.empty_cache()
        if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    head.eval()
    scores = []
    with torch.no_grad():
        for i in range(len(X_test_t)):
            x = X_test_t[i].T.cuda()  # (14, 60)
            flat = x.reshape(N_S, 1, W)
            mask = torch.ones(N_S, W).cuda()
            out = moment_model(x_enc=flat, input_mask=mask)
            h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
            h = h.mean(1).reshape(1, N_S, D_M)
            xh, _, _ = head(h)
            scores.append(float(((x-xh)**2).mean().item()))
    scores = np.array(scores)
    result = eval_scores("MOMENT", scores, y_test)
    with open(f"{OUT}/baseline_moment_ncmapss.json","w") as f: json.dump(result,f,indent=2)

log("Done.")
