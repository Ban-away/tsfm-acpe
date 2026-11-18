# -*- coding: utf-8 -*-
"""TEP per-scenario Chronos: Top-14 + BS=8 + W=30 + 300窗口 + 100测试/场景。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import pyreadr
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W=30; STR=30; EP=100; BS=8; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
MAX_SENSORS=14
MAX_TRAIN=300
MAX_TEST_PER=100
log("=== TEP Chronos per-scenario (Top-14, BS=8) ===")
# 加载
normal = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_FaultFree_Training.RData")
df_n = normal[list(normal.keys())[0]]
faulty = pyreadr.read_r("/root/autodl-tmp/data/TEP/TEP_Faulty_Training.RData")
df_f = faulty[list(faulty.keys())[0]]
sensor_cols = [c for c in df_n.columns if c not in ["faultNumber","simulationRun","sample"]]
log(f"Normal: {df_n.shape}, Faulty: {df_f.shape}, sensors: {len(sensor_cols)}")
# Top-14选择
X_n = np.nan_to_num(df_n[sensor_cols].values.astype(np.float32))
var = np.var(X_n, axis=0)
top14_idx = np.argsort(var)[-MAX_SENSORS:]
top14_cols = [sensor_cols[i] for i in top14_idx]
log(f"Top-14: {top14_cols}")
# 训练数据
X_train = np.nan_to_num(df_n[top14_cols].values.astype(np.float32))
N_S = MAX_SENSORS
# 窗口化（限制300）
windows = []
for t in range(W-1, len(X_train), STR):
    windows.append(X_train[t-W+1:t+1].T)
    if len(windows) >= MAX_TRAIN:
        break
windows = np.array(windows)
log(f"Train windows: {len(windows)}")
mx = windows.mean(axis=(0,2)); sx = windows.std(axis=(0,2))+1e-6
nt = len(windows)*2//3
train_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt)]
val_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt, len(windows))]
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
FROZEN=True
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a} D_M={D_M}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train()
FROZEN=True; head.train()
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
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
# per-scenario测试（每场景限制100窗口）
results = {}
for ft in sorted(df_f["faultNumber"].unique()):
    mask = df_f["faultNumber"]==ft
    df_ft = df_f[mask]
    X_ft = np.nan_to_num(df_ft[top14_cols].values.astype(np.float32))
    # TEP标准：前480行正常，之后故障
    n_normal = min(480, len(X_ft))
    labels = np.zeros(len(X_ft)); labels[n_normal:] = 1
    tw=[]; tl=[]
    for t in range(W-1, len(X_ft), STR):
        tw.append(X_ft[t-W+1:t+1].T); tl.append(1 if labels[t-W+1:t+1].sum()>W//2 else 0)
        if len(tw) >= MAX_TEST_PER: break
    if len(tw)<5: continue
    tw=np.array(tw); tl=np.array(tl)
    scores=[]
    with torch.no_grad():
        for i in range(len(tw)):
            x=torch.tensor((tw[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
    scores=np.nan_to_num(scores)
    if len(np.unique(tl))>1:
        pr=average_precision_score(tl,scores); auc=roc_auc_score(tl,scores)
        f1=f1_score(tl,(scores>thr).astype(int),zero_division=0)
        prec=precision_score(tl,(scores>thr).astype(int),zero_division=0)
        rec=recall_score(tl,(scores>thr).astype(int),zero_division=0)
    else: pr=auc=f1=prec=rec=0
    fpr=float(np.mean(scores[tl==0]>thr)) if (tl==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    results[int(ft)]={"pr_auc":round(pr,4),"auc":round(auc,4),"f1":round(f1,4),"precision":round(prec,4),"recall":round(rec,4),"fpr":round(fpr,4),"score":round(score,4),"n":len(tl)}
    log(f"  Fault {ft}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
all_pr = np.mean([r["pr_auc"] for r in results.values()])
all_f1 = np.mean([r["f1"] for r in results.values()])
all_score = np.mean([r["score"] for r in results.values()])
# 泄漏检查
n_runs = set(df_n["simulationRun"].unique())
f_runs = set(df_f["simulationRun"].unique())
overlap = len(n_runs & f_runs)
log(f"\nMean: PR-AUC={all_pr:.4f} F1={all_f1:.4f} SCORE={all_score:.4f}")
log(f"Leakage: overlap={overlap} (expected: same run IDs but different simulations)")
with open(f"{OUT}/tep_chronos_per_scenario.json","w") as f:
    json.dump({"results":results,"mean_pr_auc":all_pr,"mean_f1":all_f1,"mean_score":all_score,"leakage_overlap":overlap,"top14":top14_cols},f,indent=2)
log("Done.")
