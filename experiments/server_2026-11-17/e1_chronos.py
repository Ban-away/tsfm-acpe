# -*- coding: utf-8 -*-
"""E1清洗在Chronos-FRD上（EP50快速协议，与消融同条件）"""
import torch, torch.nn as nn, numpy as np, sys, io, json, time, h5py, pandas as pd, random
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--clean_mode", type=str, default="raw", choices=["raw", "sigma3", "quantile"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=50; BS=64; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
TEST_UNITS=[11,14,15,20]; TRAIN_UNITS=[2,5,10,16,18]

with h5py.File(H5,"r") as f:
    A=f["A_dev"][:]; X_s=f["X_s_dev"][:]; W_dev=f["W_dev"][:]
df=pd.DataFrame({"unit":A[:,0].astype(int),"cycle":A[:,1].astype(int)})
for i in range(14): df[f"s{i}"]=X_s[:,i]
for i in range(W_dev.shape[1]): df[f"w{i}"]=W_dev[:,i]
df["label"]=0
for u in df["unit"].unique():
    idx=np.where(df["unit"]==u)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):],df.columns.get_loc("label")]=1
sensor_cols=[f"s{i}" for i in range(14)]
cond_cols=[f"w{i}" for i in range(W_dev.shape[1])]
N_S=14; COND_DIM=W_dev.shape[1]

def make_windows(units):
    ws,cs,ls=[],[],[]
    for u in units:
        ud=df[df["unit"]==u].reset_index(drop=True)
        X=ud[sensor_cols].values.astype(np.float32)
        C=ud[cond_cols].values.astype(np.float32)
        y=ud["label"].values
        for t in range(W-1,len(X),STR):
            if t+1<len(ud) and ud["cycle"][t+1]<3: continue
            ws.append(X[t-W+1:t+1].T); cs.append(C[t-W+1:t+1].mean(0))
            ls.append(1 if y[t-W+1:t+1].sum()>W//2 else 0)
    return np.array(ws),np.array(cs),np.array(ls)

X_train,C_train,y_train=make_windows(TRAIN_UNITS)
X_test,C_test,y_test=make_windows(TEST_UNITS)
random.seed(args.seed)
if len(X_train)>5000:
    idx=random.sample(range(len(X_train)),5000)
    X_train=X_train[idx]; C_train=C_train[idx]; y_train=y_train[idx]

# ===== 清洗（仅训练数据，逐传感器） =====
X_train_orig = X_train.copy()
if args.clean_mode == "sigma3":
    for s in range(N_S):
        col = X_train[:,s,:]
        mu,sd = col.mean(), col.std()+1e-8
        X_train[:,s,:] = np.clip(col, mu-3*sd, mu+3*sd)
elif args.clean_mode == "quantile":
    for s in range(N_S):
        col = X_train[:,s,:]
        lo,hi = np.percentile(col,1), np.percentile(col,99)
        X_train[:,s,:] = np.clip(col, lo, hi)
delta = float(np.abs(X_train - X_train_orig).mean())
log(f"清洗: {args.clean_mode}, data_delta={delta:.6f}")

mx=X_train[y_train==0].mean(axis=(0,2)); sx=X_train[y_train==0].std(axis=(0,2))+1e-8
cmx=C_train[y_train==0].mean(0); csx=C_train[y_train==0].std(0)+1e-8
train_t=[torch.tensor((X_train[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in range(len(X_train))]
train_c=[torch.tensor((C_train[i]-cmx)/csx,dtype=torch.float32) for i in range(len(X_train))]
val_t=train_t[:500]; train_t=train_t[500:]
val_c=train_c[:500]; train_c=train_c[500:]

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IN(nn.Module):
    def forward(self,x,ls=None):
        s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x
class Head(nn.Module):
    def __init__(self,ns,dm,w,lat,cd):
        super().__init__(); e=ns*dm
        self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
        self.film=nn.Linear(cd,lat*2); self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w)
        self.ns=ns; self.dm=dm
    def forward(self,h,cond):
        B=h.shape[0]//self.ns
        p=h[:,:-2,:].mean(1).reshape(B,self.ns,self.dm); f=p.reshape(B,-1)
        mu=self.to_mu(f); lv=self.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=self.film(cond).chunk(2,dim=-1)
        g=torch.clamp(g,-10,10); b=torch.clamp(b,-10,10)
        z=z*(1+g)+b
        return self.re(self.fl(z).reshape(B,self.ns,self.dm)),mu,lv

torch.manual_seed(args.seed); np.random.seed(args.seed)
pipe=Chronos2Pipeline.from_pretrained("/root/autodl-tmp/models/amazon/chronos-2",device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent,parts[-1],IN())
pipe.model.train()
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape
head=Head(N_S_a,D_M,W,LATENT,COND_DIM).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
all_p=[p for g in opt.param_groups for p in g["params"]]
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i] for i in idx]).cuda()
        conds=torch.stack([train_c[i] for i in idx]).cuda()
        context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h,conds)
            r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss=r+BETA*kl
            if torch.isnan(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_p): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_p,GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
pipe.model.eval(); head.eval()

def score_set(ts,cs):
    out=[]
    with torch.no_grad():
        for i in range(len(ts)):
            x=ts[i].cuda(); cond=cs[i].cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            xh,_,_=head(h,cond.unsqueeze(0)); out.append(float(((x-xh)**2).mean().item()))
    return np.array(out)

vs=score_set(val_t,val_c)
scores=[]; test_t=[torch.tensor((X_test[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in range(len(X_test))]
test_c=[torch.tensor((C_test[i]-cmx)/csx,dtype=torch.float32) for i in range(len(X_test))]
scores=score_set(test_t,test_c)
vs=np.nan_to_num(vs); scores=np.nan_to_num(scores)
pr=average_precision_score(y_test,scores); auc=roc_auc_score(y_test,scores)
thr=np.percentile(vs,99)
pred=(scores>thr).astype(int)
f1=f1_score(y_test,pred,zero_division=0); prec=precision_score(y_test,pred,zero_division=0)
fpr=float(np.mean(scores[y_test==0]>thr)) if (y_test==0).sum()>0 else 0
score=(f1+pr+auc+prec+(1-fpr))/5
log(f"{args.clean_mode} s{args.seed}: F1={f1:.4f} AUC={auc:.4f} PR={pr:.4f} SCORE={score:.4f}")
result={"experiment":"E1 Chronos-FRD cleaning","clean_mode":args.clean_mode,"seed":args.seed,
        "f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),
        "fpr":round(fpr,4),"score":round(score,4),"data_delta":round(delta,6),
        "protocol":"EP50+5000w+E3协议(发动机不相交)+FiLM+P99固定","time":round(time.time()-t0,1)}
json.dump(result,open(f"{OUT}/e1_chronos_{args.clean_mode}_s{args.seed}.json","w"),indent=2)
log("DONE")
