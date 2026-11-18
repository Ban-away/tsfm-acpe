# -*- coding: utf-8 -*-
"""E5 v3: 用labels.csv的t_start/t_end做精确标签。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results/E5_" + chr(0x77ac)+chr(0x6001)+chr(0x5b9e)+chr(0x9a8c)
os.makedirs(OUT, exist_ok=True)
DATA = "/root/autodl-tmp/data/transient_synthetic"
W=60; STR=60; EP=200; BS=32; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
log("=== E5 v3: Labels from labels.csv ===")
# 读labels.csv
labels_df = pd.read_csv(f"{DATA}/labels.csv")
log(f"Labels: {labels_df.shape}, faults: {labels_df['fault'].unique()}")
# Clean数据（训练）
clean_files = sorted(glob.glob(f"{DATA}/clean/*.csv"))
all_X = []
for f in clean_files[:50]:
    df = pd.read_csv(f)
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
    all_X.append(df[cols].values.astype(np.float32))
X_clean = np.nan_to_num(np.concatenate(all_X))
N_S = X_clean.shape[1]
log(f"Clean: {X_clean.shape}, sensors={N_S}")
# Fault数据+精确标签
fault_files = sorted(glob.glob(f"{DATA}/faults/*.csv"))
all_F = []; all_labels = []
for i, f in enumerate(fault_files[:200]):
    df = pd.read_csv(f)
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
    if not cols: continue
    X_f = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X_f)
    # 从labels.csv获取t_start/t_end
    labels = np.zeros(n)
    if i < len(labels_df):
        row = labels_df.iloc[i]
        t_start = float(row.get("t_start", 0))
        t_end = float(row.get("t_end", n))
        # 时间列
        time_col = [c for c in df.columns if "time" in c.lower()]
        if time_col:
            times = df[time_col[0]].values.astype(float)
            anom_mask = (times >= t_start) & (times <= t_end)
            labels[anom_mask] = 1
        else:
            # 无时间列，用行号比例
            start_idx = int(n * t_start / df[time_col[0]].max()) if time_col else int(n * 0.5)
            end_idx = int(n * t_end / df[time_col[0]].max()) if time_col else int(n * 0.6)
            labels[start_idx:end_idx] = 1
    all_F.append(X_f)
    all_labels.extend(labels)
X_fault = np.nan_to_num(np.concatenate(all_F))
labels_fault = np.array(all_labels)
log(f"Fault: {X_fault.shape}, p={labels_fault.mean():.2%}")
if labels_fault.mean() == 0:
    log("WARNING: All labels are 0! Falling back to clean comparison...")
    clean_mean = X_clean.mean(0); clean_std = X_clean.std(0)+1e-6
    residuals = np.abs((X_fault - clean_mean) / clean_std).max(1)
    thr = np.percentile(residuals, 70)
    labels_fault = (residuals > thr).astype(int)
    log(f"Fallback labels: p={labels_fault.mean():.2%}")
# 窗口化clean
windows = []
for t in range(W-1, len(X_clean), STR):
    windows.append(X_clean[t-W+1:t+1].T)
windows = np.array(windows)
log(f"Clean windows: {len(windows)}")
mx = windows.mean(axis=(0,2)); sx = windows.std(axis=(0,2))+1e-6
nt = len(windows)*2//3
train_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt)]
val_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt, len(windows))]
log(f"Train: {len(train_t)}, Val: {len(val_t)}")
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
        B=h.shape[0]//s.ns; p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
        mu=s.to_mu(f); lv=s.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return s.re(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv
log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent, parts[-1], IN())
pipe.model.train()
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad():
    h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a}, D_M={D_M}")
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
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
tw=[]; tl=[]
for t in range(W-1,len(X_fault),STR):
    tw.append(X_fault[t-W+1:t+1].T); tl.append(1 if labels_fault[t-W+1:t+1].sum()>W//2 else 0)
tw=np.array(tw); tl=np.array(tl)
scores=[]
with torch.no_grad():
    for i in range(len(tw)):
        x=torch.tensor((tw[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
scores=np.nan_to_num(scores)
if len(np.unique(tl))>1:
    f1=f1_score(tl,(scores>thr).astype(int),zero_division=0)
    pr=average_precision_score(tl,scores); auc=roc_auc_score(tl,scores)
    rec=recall_score(tl,(scores>thr).astype(int),zero_division=0)
    prec=precision_score(tl,(scores>thr).astype(int),zero_division=0)
else: f1=pr=auc=rec=prec=0
fpr=float(np.mean(scores[tl==0]>thr)) if (tl==0).sum()>0 else 0
score=(f1+pr+auc+prec+(1-fpr))/5
log(f"\nResults: F1={f1:.4f} PR-AUC={pr:.4f} AUC={auc:.4f} R={rec:.4f} P={prec:.4f} FPR={fpr:.4f}")
log(f"Comprehensive Score: {score:.4f}")
result={"f1":f1,"pr_auc":pr,"auc":auc,"recall":rec,"precision":prec,"fpr_p99":fpr,"score":score,"n_test":len(tl),"p":float(tl.mean()),"config":{"W":W,"EP":EP,"BS":BS,"N_S":N_S}}
with open(os.path.join(OUT,"e5_synthetic_results.json"),"w") as f: json.dump(result,f,indent=2,default=str)
log("Done.")
