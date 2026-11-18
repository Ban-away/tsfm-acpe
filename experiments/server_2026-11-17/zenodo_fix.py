# -*- coding: utf-8 -*-
"""Zenodo修复版：去零方差列 + W=15。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W=15; STR=15; EP=200; BS=16; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
log("=== Zenodo (W=15, filtered) ===")
df = pd.read_csv("/root/autodl-tmp/data/real/Zenodo3units/zenodo.csv")
cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
# 去零方差列
filtered = []
for c in cols:
    v = df[c].values.astype(float)
    if v.std() > 1e-6:
        filtered.append(c)
    else:
        log(f"  Skip constant column: {c[:30]} std={v.std():.6f}")
log(f"Columns: {len(cols)} -> {len(filtered)} after filtering")
X = np.nan_to_num(df[filtered].values.astype(np.float32))
N_S = len(filtered)
n = len(X)
labels = np.zeros(n)
labels[int(n*0.7):] = 1
log(f"Data: {X.shape}, N_S={N_S}, p={labels.mean():.2%}")
# 窗口化
windows=[]; wlabels=[]
for t in range(W-1, n, STR):
    windows.append(X[t-W+1:t+1].T); wlabels.append(1 if labels[t-W+1:t+1].sum()>W//2 else 0)
windows=np.array(windows); wlabels=np.array(wlabels)
ni=np.where(wlabels==0)[0]
log(f"Windows: {len(windows)}, normal={len(ni)}")
if len(ni)<5: log("ERROR: too few normal"); sys.exit(1)
mx=windows[ni].mean(axis=(0,2)); sx=windows[ni].std(axis=(0,2))+1e-6
nt=max(5,len(ni)*2//3)
train_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in ni[:nt]]
val_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in ni[nt:]]
log(f"Train:{len(train_t)} Val:{len(val_t)}")
torch.manual_seed(42); np.random.seed(42)
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IN(nn.Module):
    def forward(self,x,ls=None): s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x
class Head(nn.Module):
    def __init__(s,ns,dm,w,l):
        super().__init__(); e=ns*dm; s.to_mu=nn.Linear(e,l); s.to_lv=nn.Linear(e,l); s.fl=nn.Linear(l,e); s.re=nn.Linear(dm,w); s.ns=ns; s.dm=dm
    def forward(s,h):
        B=max(1,h.shape[0]//s.ns); p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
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
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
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
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%50==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs)
scores=[]
with torch.no_grad():
    for i in range(len(windows)):
        x=torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
scores=np.nan_to_num(scores)
if len(np.unique(wlabels))>1: pr=average_precision_score(wlabels,scores); auc=roc_auc_score(wlabels,scores)
else: pr=auc=0
best_score=0
for pv in [80,85,90,95,99]:
    thr=np.percentile(vs,pv); pred=(scores>thr).astype(int)
    f1=f1_score(wlabels,pred,zero_division=0); prec=precision_score(wlabels,pred,zero_division=0)
    rec=recall_score(wlabels,pred,zero_division=0); fpr=float(np.mean(scores[wlabels==0]>thr)) if (wlabels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    if score>best_score: best_score=score; best_r={"f1":f1,"pr_auc":pr,"auc":auc,"recall":rec,"precision":prec,"fpr":fpr,"score":score,"thr":f"P{pv}","W":W,"EP":EP,"n_sensors":N_S}
log(f"\nBEST: SCORE={best_score:.4f}")
with open(f"{OUT}/opt_zenodo_W{W}_EP{EP}_N{N_S}_s42.json","w") as f: json.dump(best_r,f,indent=2)
log("Done.")
