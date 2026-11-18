# -*- coding: utf-8 -*-
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DATA = "/root/autodl-tmp/data/Petrobras"
W=30; STR=30; EP=50; BS=16; LATENT=64; BETA=0.001; WD=0.001
log("=== Petrobras Frozen Encoder ===")
df = pd.read_csv(sorted(glob.glob(DATA + "/*.csv"))[0])
sensor_cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
if len(sensor_cols)>14:
    var=np.var(df[sensor_cols].values.astype(np.float32),0)
    sensor_cols=[sensor_cols[i] for i in np.argsort(var)[-14:]]
X=np.nan_to_num(df[sensor_cols].values.astype(np.float32))
n=len(X); split=int(n*0.6); labels=np.zeros(n); labels[split:]=1
windows=[]; wl=[]
for t in range(W-1,n,STR):
    windows.append(X[t-W+1:t+1].T); wl.append(1 if labels[t-W+1:t+1].sum()>W//2 else 0)
windows=np.array(windows); wl=np.array(wl)
normal_idx=np.where(wl==0)[0]
log(f"Windows: {len(windows)}, normal={len(normal_idx)}")
mx=windows[normal_idx].mean(axis=(0,2)); sx=windows[normal_idx].std(axis=(0,2))+1e-6
n_train=max(5,len(normal_idx)*2//3)
train_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in normal_idx[:n_train]]
val_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in normal_idx[n_train:]]
N_S=len(sensor_cols)
torch.manual_seed(42)
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IN(nn.Module):
    def forward(self,x,ls=None): s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x
class Head(nn.Module):
    def __init__(s,ns,dm,w,l):
        super().__init__(); e=ns*dm; s.to_mu=nn.Linear(e,l); s.to_lv=nn.Linear(e,l); s.fl=nn.Linear(l,e); s.re=nn.Linear(dm,w); s.ns=ns; s.dm=dm
    def forward(s,h):
        B=h.shape[0]//s.ns; p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
        mu=s.to_mu(f); lv=s.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return s.re(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv
log("Loading Chronos-2 (frozen)...")
pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent,parts[-1],IN())
pipe.model.eval()  # FROZEN
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.no_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
opt=torch.optim.AdamW(head.parameters(),lr=5e-3,weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t))
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.no_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
        xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
        opt.zero_grad(); loss.backward(); opt.step()
    sch.step()
    if (ep+1)%10==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
val_s=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); val_s.append(float(((x-xh)**2).mean().item()))
scores=[]
with torch.no_grad():
    for i in range(len(windows)):
        x=torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
scores=np.nan_to_num(scores); val_s=np.nan_to_num(val_s)
thr=np.percentile(val_s,99)
f1=f1_score(wl,(scores>thr).astype(int),zero_division=0)
pr=average_precision_score(wl,scores) if len(np.unique(wl))>1 else 0
auc=roc_auc_score(wl,scores) if len(np.unique(wl))>1 else 0.5
log(f"\nFrozen: F1={f1:.4f} PR-AUC={pr:.4f} AUC={auc:.4f}")
result={"mode":"frozen","f1":f1,"pr_auc":pr,"auc":auc,"config":{"W":W,"EP":EP}}
with open("/root/autodl-tmp/logs_results/petrobras_frozen.json","w") as f: json.dump(result,f,indent=2,default=str)
log("Done.")
