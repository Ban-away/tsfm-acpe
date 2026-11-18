# -*- coding: utf-8 -*-
"""E1 v3: 减小故障幅度 + 检测增益(清洗前后F1对比)。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, h5py
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT_DIR = "/root/autodl-tmp/logs_results/E1_" + chr(0x6e05) + chr(0x6d17) + chr(0x589e) + chr(0x76ca)
os.makedirs(OUT_DIR, exist_ok=True)
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=100; BS=16; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
log("=== E1-DS02 v3: Small faults + Detection gain ===")
with h5py.File(DS02, "r") as f:
    X_s = np.array(f["X_s_dev"][:]).astype(np.float32)
    Y_unit = np.array(f["Y_dev"][:]).flatten()
labels = np.zeros(len(Y_unit))
for u in np.unique(Y_unit):
    mask = Y_unit == u; idx = np.where(mask)[0]; n = len(idx)
    labels[idx[int(n*0.7):]] = 1
np.random.seed(42)
ni = np.where(labels == 0)[0]; ai = np.where(labels == 1)[0]
np.random.shuffle(ni); np.random.shuffle(ai)
sel = np.concatenate([ni[:70000], ai[:30000]])
np.random.shuffle(sel)
X = np.nan_to_num(X_s[sel]); y = labels[sel]; N_S = X.shape[1]
log(f"Data: {X.shape}, p={y.mean():.2%}")
# 注入小幅度故障（bias+2, spike+10, drift+0.1）
X_faulty = X.copy()
ni2 = np.where(y == 0)[0]
n_inj = int(len(ni2) * 0.15)
inj_idx = np.random.choice(ni2, n_inj, replace=False)
faults = {"bias": 0, "spike": 0, "drift": 0}
for idx in inj_idx:
    r = np.random.random(); s = np.random.randint(N_S)
    if r < 0.5: X_faulty[idx, s] += np.random.uniform(1, 5); faults["bias"] += 1  # 小bias
    elif r < 0.8: X_faulty[idx, s] += np.random.uniform(5, 15); faults["spike"] += 1  # 小spike
    else: X_faulty[idx, :] += np.random.uniform(0.01, 0.05, N_S); faults["drift"] += 1  # 小drift
log(f"Injected (small): {faults}")
# 窗口化
wc, wf, wl = [], [], []
for t in range(W-1, len(X), STR):
    wc.append(X[t-W+1:t+1].T); wf.append(X_faulty[t-W+1:t+1].T)
    wl.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
wc = np.array(wc); wf = np.array(wf); wl = np.array(wl)
ni3 = np.where(wl == 0)[0]
log(f"Windows: {len(wc)}, normal={len(ni3)}")
mx = wc[ni3].mean(axis=(0,2)); sx = wc[ni3].std(axis=(0,2)) + 1e-6
nt = max(5, len(ni3)*2//3)
train_t = [torch.tensor((wc[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in ni3[:nt]]
val_t = [torch.tensor((wc[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in ni3[nt:]]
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
    if (ep+1)%25==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
# 检测增益：比较用clean vs faulty vs cleaned数据的检测F1
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
def detect_scores(data_windows):
    scores=[]
    with torch.no_grad():
        for i in range(len(data_windows)):
            x=torch.tensor((data_windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
    return np.nan_to_num(scores)
# Arm A: faulty直接检测
sa = detect_scores(wf)
fa = f1_score(wl,(sa>thr).astype(int),zero_division=0)
# Arm C: Chronos重构清洗后检测
wc_cleaned = []
with torch.no_grad():
    for i in range(len(wf)):
        x=torch.tensor((wf[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); recon=xh[0].cpu().numpy()*sx[:,None]+mx[:,None]
        wc_cleaned.append(recon)
wc_cleaned = np.array(wc_cleaned)
sc = detect_scores(wc_cleaned)
fc = f1_score(wl,(sc>thr).astype(int),zero_division=0)
# RMSE
ra=np.sqrt(np.mean([np.mean((wf[i]-wc[i])**2) for i in range(min(200,len(wf)))]))
rc=np.sqrt(np.mean([np.mean((wc_cleaned[i]-wc[i])**2) for i in range(min(200,len(wc_cleaned)))]))
log(f"\nResults:")
log(f"  RMSE: faulty={ra:.4f} cleaned={rc:.4f} reduction={(1-rc/ra)*100:.1f}%")
log(f"  Detection F1: faulty={fa:.4f} cleaned={fc:.4f} gain={fc-fa:+.4f}")
result={"arm":"E1_DS02_v3","cleaning":{"rmse_faulty":float(ra),"rmse_cleaned":float(rc),"reduction":float((1-rc/ra)*100)},
        "detection":{"f1_faulty":float(fa),"f1_cleaned":float(fc),"gain":float(fc-fa)},"faults":faults}
with open(os.path.join(OUT_DIR,"e1_ds02_seed42.json"),"w") as f: json.dump(result,f,indent=2,default=str)
log("Done.")
