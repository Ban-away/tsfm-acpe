# -*- coding: utf-8 -*-
"""检测延迟用Chronos-FRD重构误差（不是MAD）。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=60; EP=50; BS=8; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

# 加载数据
with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"]==u; idx = np.where(mask)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]
N_S = 14

# 训练数据
def make_windows(units):
    windows=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W-1, len(X), STR):
            windows.append(X[t-W+1:t+1].T); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

X_train, y_train = make_windows(TRAIN_UNITS)
mx = X_train[y_train==0].mean(axis=(0,2)); sx = X_train[y_train==0].std(axis=(0,2))+1e-8
train_t = [torch.tensor((X_train[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in np.where(y_train==0)[0][:5000]]
val_t = train_t[:500]; train_t = train_t[500:]
log(f"Train:{len(train_t)} Val:{len(val_t)}")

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
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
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

# 验证集阈值
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
log(f"Threshold(P99)={thr:.6f}")

# 检测延迟：每个测试机组的per-window重构误差时间线
delay_results={}
for u in TEST_UNITS:
    ud=df[df["unit"]==u].reset_index(drop=True)
    X_u=ud[sensor_cols].values.astype(np.float32); y_u=ud["label"].values
    dep_start=np.where(y_u==1)[0]
    if len(dep_start)==0:
        log(f"Unit {u}: no degradation"); continue
    dep_start=dep_start[0]
    scores_u=[]; window_starts=[]
    with torch.no_grad():
        for t in range(W-1, len(X_u), STR):
            x=torch.tensor((X_u[t-W+1:t+1].T-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            xh,_,_=head(h); scores_u.append(float(((x-xh)**2).mean().item()))
            window_starts.append(t-W+1)
    scores_u=np.array(scores_u); window_starts=np.array(window_starts)
    # k=1,3,5连续告警
    for k in [1,3,5]:
        alarm=np.zeros(len(scores_u))
        for i in range(k-1,len(scores_u)):
            if np.all(scores_u[i-k+1:i+1]>thr):
                alarm[i]=1
        first_alarm=np.where(alarm==1)[0]
        if len(first_alarm)>0:
            delay=dep_start-window_starts[first_alarm[0]]
            delay_results[f"u{u}_k{k}"]={"delay":int(delay),"alarm":True,"alarm_step":int(window_starts[first_alarm[0]]),"dep_start":int(dep_start)}
        else:
            delay_results[f"u{u}_k{k}"]={"delay":None,"alarm":False,"dep_start":int(dep_start)}
    log(f"Unit {u}: dep_start={dep_start}, k=1 delay={delay_results[f'u{u}_k1']['delay']}")

# 保存per-window分数（用于绘图）
np.savez(f"{OUT}/detection_delay_chronos_scores.npz", **{f"u{u}": scores_u for u in TEST_UNITS if f"u{u}_k1" in delay_results})
with open(f"{OUT}/detection_delay_chronos.json","w") as f: json.dump(delay_results,f,indent=2)
log("Done.")
