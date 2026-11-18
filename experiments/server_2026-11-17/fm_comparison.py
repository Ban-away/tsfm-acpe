# -*- coding: utf-8 -*-
"""5.4节预训练范式对比：Moirai + MOMENT — 接入与Chronos-FRD相同的检测头。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=100; BS=8; LATENT=64; BETA=0.001; WD=0.001; LR_HEAD=5e-3; GRAD_CLIP=1.0
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

# 加载数据
with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"] == u; idx = np.where(mask)[0]; n = len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]
N_S = 14

def make_windows(units):
    windows=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W-1, len(X), STR):
            windows.append(X[t-W+1:t+1].T); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

X_train, y_train = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
mx = X_train[y_train==0].mean(axis=(0,2)); sx = X_train[y_train==0].std(axis=(0,2))+1e-6
train_t = [torch.tensor((X_train[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in np.where(y_train==0)[0]]
val_t = train_t[:len(train_t)//5]; train_t = train_t[len(train_t)//5:]
log(f"Train:{len(train_t)} Val:{len(val_t)} Test:{len(X_test)}")

class Head(nn.Module):
    def __init__(s, ns, dm, w, lat):
        super().__init__(); e=ns*dm; s.to_mu=nn.Linear(e,lat); s.to_lv=nn.Linear(e,lat)
        s.fl=nn.Linear(lat,e); s.re=nn.Linear(dm,w); s.ns=ns; s.dm=dm
    def forward(s,h):
        B=h.shape[0]//s.ns; p=h.mean(1).reshape(B,s.ns,s.dm) if h.dim()==3 else h.reshape(B,s.ns,s.dm)
        f=p.reshape(B,-1); mu=s.to_mu(f); lv=s.to_lv(f)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return s.re(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv

def run_model(name, encode_fn, D_M):
    log(f"\n=== {name} ===")
    head=Head(N_S, D_M, W, LATENT).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=LR_HEAD,weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_t)); head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS]; B=len(idx)
            ctxs=torch.stack([train_t[i] for i in idx]).cuda()
            with torch.no_grad():
                h=encode_fn(ctxs)
            with torch.enable_grad():
                xh,mu,lv=head(h)
                r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
                if torch.isnan(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),GRAD_CLIP); opt.step()
        sch.step(); torch.cuda.empty_cache()
        if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    head.eval()
    vs=[]
    with torch.no_grad():
        for i in range(len(val_t)):
            x=val_t[i].cuda(); h=encode_fn(x.unsqueeze(0)); xh,_,_=head(h)
            vs.append(float(((x-xh)**2).mean().item()))
    thr=np.percentile(vs,99)
    scores=[]
    with torch.no_grad():
        for i in range(len(X_test)):
            x=torch.tensor((X_test[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
            h=encode_fn(x.unsqueeze(0)); xh,_,_=head(h)
            scores.append(float(((x-xh)**2).mean().item()))
    scores=np.array(scores)
    if len(np.unique(y_test))>1:
        pr=average_precision_score(y_test,scores); auc=roc_auc_score(y_test,scores)
        f1=f1_score(y_test,(scores>thr).astype(int),zero_division=0)
        prec=precision_score(y_test,(scores>thr).astype(int),zero_division=0)
        fpr=float(np.mean(scores[y_test==0]>thr)) if (y_test==0).sum()>0 else 0
        score=(f1+pr+auc+prec+(1-fpr))/5
        log(f"  {name}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
        return {"method":name,"f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"score":round(score,4)}
    return {"method":name}

results={}

# === MOMENT ===
try:
    from momentfm import MOMENTModel
    moment_model = MOMENTModel.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
    moment_model.eval()
    def encode_moment(ctxs):
        # ctxs: (B, N_S, W) -> 需要转成 (B*N_S, W) 或 (B, W, N_S)
        B, ns, w = ctxs.shape
        flat = ctxs.reshape(B*ns, w)
        with torch.no_grad():
            out = moment_model(flat.unsqueeze(1))  # MOMENT expects (batch, channel, length)
        h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        # h: (B*ns, seq, dim) -> 取均值 -> (B*ns, dim) -> reshape (B, ns*dim) 不对
        # 需要按传感器分组
        h = h.mean(1)  # (B*ns, dim)
        h = h.reshape(B, ns, -1).reshape(B, -1)  # (B, ns*dim)
        return h.reshape(B*ns, 1, h.shape[-1]//ns)  # 不太对，简化
    # 简化：直接用MOMENT的embedding
    D_M_MOMENT = 256  # MOMENT的embedding维度
    def encode_moment_simple(ctxs):
        B, ns, w = ctxs.shape
        flat = ctxs.reshape(B*ns, w).unsqueeze(1)  # (B*ns, 1, W)
        with torch.no_grad():
            out = moment_model(flat)
        h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
        return h.mean(1).reshape(B, ns, h.shape[-1])  # (B, ns, dim)
    results["moment"] = run_model("MOMENT", encode_moment_simple, D_M_MOMENT)
except Exception as e:
    log(f"MOMENT error: {e}")
    results["moment"] = {"error": str(e)}

# === Moirai ===
try:
    from uni2ts import load_model
    moirai_model = load_model("/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base")
    moirai_model.eval().cuda()
    D_M_MOIRAI = 256  # Moirai base的embedding维度
    def encode_moirai(ctxs):
        B, ns, w = ctxs.shape
        flat = ctxs.reshape(B*ns, w)
        with torch.no_grad():
            # Moirai的API可能不同，尝试直接forward
            out = moirai_model(flat.unsqueeze(-1))  # (B*ns, W, 1)
        h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0] if isinstance(out, tuple) else out
        return h.mean(1).reshape(B, ns, h.shape[-1])
    results["moirai"] = run_model("Moirai", encode_moirai, D_M_MOIRAI)
except Exception as e:
    log(f"Moirai error: {e}")
    results["moirai"] = {"error": str(e)}

with open(f"{OUT}/pretraining_comparison.json","w") as f: json.dump(results,f,indent=2)
log("Done.")
