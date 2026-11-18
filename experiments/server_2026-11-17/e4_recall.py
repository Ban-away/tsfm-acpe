# -*- coding: utf-8 -*-
"""E4: 真实故障recall（正确HDF5加载）。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, h5py
from sklearn.metrics import f1_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL="/root/autodl-tmp/models/amazon/chronos-2"
DS02="/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60;STR=60;EP=100;BS=16;LATENT=64;BETA=0.001;WD=0.001;LR_ENC=1e-3;LR_HEAD=5e-3;GRAD_CLIP=1.0
log("=== E4: Real Fault Recall ===")
with h5py.File(DS02,"r") as f:
    X_s=np.array(f["X_s_dev"][:]).astype(np.float32); Y=np.array(f["Y_dev"][:]).flatten()
N=min(50000,len(X_s)); X=np.nan_to_num(X_s[:N]); y=Y[:N]; N_S=X.shape[1]
# 窗口化
wc,wl=[],[]
for t in range(W-1,N,STR):
    wc.append(X[t-W+1:t+1].T); wl.append(1 if y[t-W+1:t+1].sum()>W//2 else 0)
wc=np.array(wc); wl=np.array(wl)
# 注入水洗+故障
np.random.seed(42); wash=wc.copy()
ni=np.where(wl==0)[0]
for i in ni: wash[i]+=wash[i].mean()*np.random.uniform(-0.2,0.2)
fi=[]
for i in ni:
    if np.random.random()<0.05:
        wash[i,np.random.randint(N_S)]+=np.random.uniform(50,100); fi.append(i)
fl=np.zeros(len(wl)); fl[fi]=1
log(f"Windows:{len(wc)} faults:{len(fi)}")
mx=wc[wl==0].mean(axis=(0,2)); sx=wc[wl==0].std(axis=(0,2))+1e-6
ti2=np.where(wl==0)[0][:200]
train_t=[torch.tensor((wc[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in ti2]
val_t=train_t[:20]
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
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t))
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
            if torch.isnan(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%25==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
thr=np.percentile(np.nan_to_num(vs),99)
scores=[]
with torch.no_grad():
    for i in range(len(wash)):
        x=torch.tensor((wash[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
scores=np.nan_to_num(scores); pred=(scores>thr).astype(int)
fpr=float(np.mean(scores[fl==0]>thr)) if (fl==0).sum()>0 else 0
rec=float(recall_score(fl,pred,zero_division=0)); f1=f1_score(fl,pred,zero_division=0)
log(f"\nF1={f1:.4f} Recall={rec:.4f} FPR_wash={fpr:.4f}")
result={"f1":f1,"recall_fault":rec,"fpr_wash":fpr,"n_faults":len(fi)}
with open("/root/autodl-tmp/logs_results/e4_recall.json","w") as f: json.dump(result,f,indent=2,default=str)
log("Done.")
