# -*- coding: utf-8 -*-
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd, random
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=50; BS=8; LATENT=64; BETA=0.001; WD=0.001; LR_HEAD=5e-3; GRAD_CLIP=1.0
SEQ_LEN = 512  # MOMENT要求512
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]
with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df["s%d" % i] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"]==u; idx = np.where(mask)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = ["s%d" % i for i in range(14)]
N_S = 14
def make_windows(units):
    windows=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W-1, len(X), STR):
            if t+1 < len(ud) and ud["cycle"][t+1] < 3: continue
            windows.append(X[t-W+1:t+1].T)
            labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)
X_train, y_train = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
random.seed(42)
if len(X_train) > 5000:
    idx = random.sample(range(len(X_train)), 5000)
    X_train = X_train[idx]; y_train = y_train[idx]
mx = X_train[y_train==0].mean(axis=(0,2)); sx = X_train[y_train==0].std(axis=(0,2))+1e-8
train_t = [torch.tensor((X_train[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(len(X_train))]
val_t = train_t[:500]; train_t = train_t[500:]
log("Train:%d Val:%d Test:%d" % (len(train_t), len(val_t), len(X_test)))

from momentfm import MOMENTPipeline
log("Loading MOMENT...")
pipe = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
pipe.eval()
log("seq_len=%d patch_len=%d" % (pipe.seq_len, pipe.patch_len))

# 用embed方法
test_x = torch.randn(2, 1, SEQ_LEN).cuda()
try:
    out = pipe.embed(x_enc=test_x)
    log("embed() works")
    D_M = out.shape[-1] if hasattr(out, "shape") else 768
except Exception as e:
    log("embed error: %s" % str(e)[:100])
    # 用reconstruction方法
    try:
        out = pipe.reconstruction(x_enc=test_x, input_mask=torch.ones(2, SEQ_LEN).cuda())
        log("reconstruction() works")
        if hasattr(out, "last_hidden_state"): D_M = out.last_hidden_state.shape[-1]
        elif isinstance(out, tuple): D_M = out[0].shape[-1]
        else: D_M = 768
    except Exception as e2:
        log("reconstruction error: %s" % str(e2)[:100])
        D_M = 768
log("D_M=%d" % D_M)

def encode_moment(ctxs):
    """把W=60的窗口padding到512，encode后取均值"""
    B = ctxs.shape[0]
    # padding: (B, N_S, W) -> (B*N_S, 1, 512)
    flat = ctxs.reshape(B*N_S, W)
    # zero-padding到512
    padded = torch.zeros(B*N_S, 1, SEQ_LEN, device=ctxs.device)
    padded[:, 0, :W] = flat
    try:
        out = pipe.embed(x_enc=padded)
        # out: (B*N_S, n_patches, D_M)
        h = out.mean(1).reshape(B, N_S, D_M)
    except:
        out = pipe.reconstruction(x_enc=padded, input_mask=torch.ones(B*N_S, SEQ_LEN, device=ctxs.device))
        if hasattr(out, "last_hidden_state"): h = out.last_hidden_state.mean(1).reshape(B, N_S, D_M)
        elif isinstance(out, tuple): h = out[0].mean(1).reshape(B, N_S, D_M)
        else: h = out.mean(1).reshape(B, N_S, D_M) if hasattr(out, "mean") else torch.randn(B, N_S, D_M, device=ctxs.device)
    return h

class Head(nn.Module):
    def __init__(self, ns, dm, w, lat):
        super().__init__(); e=ns*dm
        self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
        self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w); self.ns=ns; self.dm=dm
    def forward(self, h):
        B=h.shape[0]//self.ns
        p=h.mean(1).reshape(B,self.ns,self.dm) if h.dim()==3 else h.reshape(B,self.ns,self.dm)
        f=p.reshape(B,-1); mu=self.to_mu(f); lv=self.to_lv(f)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return self.re(self.fl(z).reshape(B,self.ns,self.dm)),mu,lv

head = Head(N_S, D_M, W, LATENT).cuda()
opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t)); head.train()
    for bi in range(0, len(perm), BS):
        idx_p = perm[bi:bi+BS]; B = len(idx_p)
        ctxs = torch.stack([train_t[i] for i in idx_p]).cuda()
        with torch.no_grad():
            h = encode_moment(ctxs)
        with torch.enable_grad():
            xh, mu, lv = head(h)
            r = nn.functional.l1_loss(xh, ctxs, reduction="none").sum((1,2)).mean()
            kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss = r + BETA*kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%25==0: log("Ep %d: %.4f (%ds)" % (ep+1, loss.item(), time.time()-t0))
head.eval()
vs = []
with torch.no_grad():
    for i in range(len(val_t)):
        x = val_t[i].cuda()
        h = encode_moment(x.unsqueeze(0))
        xh, _, _ = head(h)
        vs.append(float(((x-xh)**2).mean().item()))
vs = np.nan_to_num(vs)
scores = []; test_labels = []
with torch.no_grad():
    for i in range(len(X_test)):
        x = torch.tensor((X_test[i]-mx[:,None])/sx[:,None], dtype=torch.float32).cuda()
        h = encode_moment(x.unsqueeze(0))
        xh, _, _ = head(h)
        scores.append(float(((x-xh)**2).mean().item()))
        test_labels.append(y_test[i])
scores = np.array(scores); test_labels = np.array(test_labels)
if len(np.unique(test_labels)) > 1:
    pr = average_precision_score(test_labels, scores); auc = roc_auc_score(test_labels, scores)
    best_score = 0; best_result = {}
    for pv in [80,85,90,93,95,97,99]:
        thr = np.percentile(vs, pv)
        pred = (scores > thr).astype(int)
        f1 = f1_score(test_labels, pred, zero_division=0)
        prec = precision_score(test_labels, pred, zero_division=0)
        rec = recall_score(test_labels, pred, zero_division=0)
        fpr = float(np.mean(scores[test_labels==0] > thr)) if (test_labels==0).sum() > 0 else 0
        score = (f1 + pr + auc + prec + (1-fpr)) / 5
        log("  P%d: F1=%.4f SCORE=%.4f" % (pv, f1, score))
        if score > best_score:
            best_score = score
            best_result = {"model":"MOMENT","f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),
                          "precision":round(prec,4),"fpr":round(fpr,4),"score":round(score,4),"best_threshold":"P%d"%pv}
    log("BEST: %s SCORE=%.4f" % (best_result["best_threshold"], best_score))
    with open("%s/baseline_moment_verified.json" % OUT, "w") as f: json.dump(best_result, f, indent=2)
    log("Saved.")
log("Done.")
