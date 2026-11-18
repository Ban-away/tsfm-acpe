# -*- coding: utf-8 -*-
"""XJTU-SY轴承振动检测：降采样+FFT→Top-N频带→Chronos-FRD。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, glob, random
from scipy.signal import welch
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=30; EP=50; BS=8; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
N_FREQ = 14
FS = 25600  # XJTU-SY采样率

# 采样部分csv（9217个太多）
csv_files = sorted(glob.glob("/root/autodl-tmp/data/XJTU-SY/*/*.csv"))
random.seed(42)
if len(csv_files) > 200:
    csv_files = random.sample(csv_files, 200)
log(f"XJTU-SY: {len(csv_files)} files sampled from 9217")

all_windows = []; all_labels = []
for cf in csv_files:
    try:
        import pandas as pd
        df = pd.read_csv(cf, header=None)
        signal = df.iloc[:, 0].values.astype(np.float32)  # 第一列振动
        if len(signal) < 1024*10: continue
        # FFT→功率谱→Top-N频带
        window_size = 1024; step = 512
        freq_bands = []
        for t in range(0, min(len(signal), 50000) - window_size, step):  # 限制长度
            win = signal[t:t+window_size]
            freqs, psd = welch(win, fs=FS, nperseg=window_size)
            top_idx = np.argsort(psd)[-N_FREQ:]
            freq_bands.append(psd[top_idx])
        if len(freq_bands) < W + 10: continue
        freq_bands = np.array(freq_bands)
        n = len(freq_bands)
        labels = np.zeros(n); labels[int(n*0.7):] = 1
        for t in range(W-1, n, STR):
            all_windows.append(freq_bands[t-W+1:t+1].T)
            all_labels.append(1 if labels[t-W+1:t+1].sum() > W//2 else 0)
    except: pass

all_windows = np.array(all_windows); all_labels = np.array(all_labels)
N_S = N_FREQ
log(f"Windows: {len(all_windows)}, normal={(all_labels==0).sum()}, anomaly={(all_labels==1).sum()}")
if len(all_windows) < 10 or (all_labels==1).sum() < 2:
    log("ERROR: Not enough data"); sys.exit(1)
if len(all_windows) > 5000:
    random.seed(42); idx = random.sample(range(len(all_windows)), 5000)
    all_windows = all_windows[idx]; all_labels = all_labels[idx]; log("Sampled to 5000")

mx = all_windows[all_labels==0].mean(axis=(0,2)); sx = all_windows[all_labels==0].std(axis=(0,2))+1e-8
norm_windows = (all_windows - mx[:,None]) / sx[:,None]
np.random.seed(42); idx = np.random.permutation(len(norm_windows))
n_train = int(len(idx)*0.6); n_val = int(len(idx)*0.2)
train_idx = [i for i in idx[:n_train] if all_labels[i]==0]
val_idx = [i for i in idx[n_train:n_train+n_val] if all_labels[i]==0]
test_idx = list(idx[n_train+n_val:])
log(f"Train:{len(train_idx)} Val:{len(val_idx)} Test:{len(test_idx)}")
train_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in train_idx]
val_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in val_idx]

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IN(nn.Module):
    def forward(self,x,ls=None): s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x
class Head(nn.Module):
    def __init__(s,ns,dm,w,lat):
        super().__init__(); e=ns*dm; s.to_mu=nn.Linear(e,lat); s.to_lv=nn.Linear(e,lat)
        s.fl=nn.Linear(lat,e); s.re=nn.Linear(dm,w); s.ns=ns; s.dm=dm
    def forward(s,h):
        B=h.shape[0]//s.ns; p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
        mu=s.to_mu(f); lv=s.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return s.re(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv
log("Loading Chronos-2...")
pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent,parts[-1],IN())
pipe.model.train()
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a} D_M={D_M}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
all_params=[p for g in opt.param_groups for p in g["params"]]
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
    for bi in range(0,len(perm),BS):
        idx_p=perm[bi:bi+BS]; B=len(idx_p)
        ctxs=torch.stack([train_t[i] for i in idx_p]).cuda(); context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
            if torch.isnan(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params,GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%25==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
scores=[]; test_labels=[]
with torch.no_grad():
    for i in test_idx:
        x=torch.tensor(norm_windows[i],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
        test_labels.append(all_labels[i])
scores=np.array(scores); test_labels=np.array(test_labels)
if len(np.unique(test_labels))>1:
    pr=average_precision_score(test_labels,scores); auc=roc_auc_score(test_labels,scores)
    f1=f1_score(test_labels,(scores>thr).astype(int),zero_division=0)
    prec=precision_score(test_labels,(scores>thr).astype(int),zero_division=0)
    rec=recall_score(test_labels,(scores>thr).astype(int),zero_division=0)
    fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"BEST: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    result={"dataset":"xjtu_sy_fft","method":"FFT+welch+Top14+Chronos-FRD","f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),
            "precision":round(prec,4),"fpr":round(fpr,4),"score":round(score,4)}
    with open(f"{OUT}/opt_xjtu_sy_fft.json","w") as f: json.dump(result,f,indent=2)
    log("Saved.")
log("Done.")
