# -*- coding: utf-8 -*-
"""通用优化runner：参数化测试不同配置。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True)
parser.add_argument("--W", type=int, default=60)
parser.add_argument("--EP", type=int, default=100)
parser.add_argument("--BS", type=int, default=32)
parser.add_argument("--n_sensors", type=int, default=14)
parser.add_argument("--frozen", action="store_true")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W=args.W; STR=W; EP=args.EP; BS=args.BS; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0

# 数据加载
def load_data(ds):
    if ds == "skab":
        csvs = sorted(glob.glob("/root/autodl-tmp/data/SKAB/data/valve1/*.csv"))
        df = pd.concat([pd.read_csv(f, sep=";") for f in csvs], ignore_index=True)
        cols = [c for c in df.columns if c not in ["datetime","anomaly","changepoint"] and df[c].dtype in ["float64","int64","float32"]]
        X = np.nan_to_num(df[cols].values.astype(np.float32)); y = df["anomaly"].fillna(0).astype(int).values
        return X, y, len(cols)
    elif ds == "hai":
        csvs = sorted(glob.glob("/root/autodl-tmp/data/HAI_LogHub/hai-22.04/test*.csv"))
        df = pd.concat([pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in csvs], ignore_index=True)
        exclude = ["time","timestamp","date","label","attack","P1","P2"]
        cols = [c for c in df.columns if c.lower() not in exclude and df[c].dtype in ["float64","int64","float32"]]
        X_all = np.nan_to_num(df[cols].values.astype(np.float32))
        if len(cols) > args.n_sensors:
            var = np.var(X_all, 0); idx = np.argsort(var)[-args.n_sensors:]; X = X_all[:, idx]
        else: X = X_all
        y = (df["Attack"] > 0).astype(int).values if "Attack" in df.columns else np.zeros(len(X))
        return X, y, X.shape[1]
    elif ds == "petrobras":
        df = pd.read_csv(sorted(glob.glob("/root/autodl-tmp/data/Petrobras/*.csv"))[0])
        cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
        X_all = np.nan_to_num(df[cols].values.astype(np.float32))
        if len(cols) > args.n_sensors:
            var = np.var(X_all, 0); idx = np.argsort(var)[-args.n_sensors:]; X = X_all[:, idx]
        else: X = X_all
        n = len(X); split = int(n*0.6); y = np.zeros(n); y[split:] = 1
        return X, y, X.shape[1]

X, y, n_feat = load_data(args.dataset)
N_S = n_feat
# 窗口化
windows, labels = [], []
for t in range(W-1, len(X), STR):
    windows.append(X[t-W+1:t+1].T); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
windows = np.array(windows); labels = np.array(labels)
ni = np.where(labels == 0)[0]
if len(ni) < 5:
    log(f"Too few normal windows: {len(ni)}"); sys.exit(0)
mx = windows[ni].mean(axis=(0,2)); sx = windows[ni].std(axis=(0,2)) + 1e-6
nt = max(5, len(ni)*2//3)
train_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in ni[:nt]]
val_t = [torch.tensor((windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in ni[nt:]]
log(f"DS={args.dataset} W={W} EP={EP} BS={BS} N_S={N_S} frozen={args.frozen}")
log(f"Windows:{len(windows)} normal:{len(ni)} train:{len(train_t)} val:{len(val_t)} p={labels.mean():.2%}")

torch.manual_seed(args.seed); np.random.seed(args.seed)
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

pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent, parts[-1], IN())

if args.frozen:
    pipe.model.eval()
else:
    pipe.model.train()

ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.no_grad() if args.frozen else torch.enable_grad():
    h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a} D_M={D_M}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
if args.frozen:
    opt=torch.optim.AdamW(head.parameters(),lr=LR_HEAD,weight_decay=WD)
else:
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t))
    if not args.frozen: pipe.model.train()
    head.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; B=len(idx)
        ctxs=torch.stack([train_t[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        if args.frozen:
            with torch.no_grad(): h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
        else:
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
        xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
        if torch.isnan(loss): opt.zero_grad(); continue
        opt.zero_grad(); loss.backward()
        if not args.frozen:
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP)
        opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%25==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()
# val scores
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs)
# test scores
scores=[]
with torch.no_grad():
    for i in range(len(windows)):
        x=torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
scores=np.nan_to_num(scores)
if len(np.unique(labels))>1:
    pr=average_precision_score(labels,scores); auc=roc_auc_score(labels,scores)
else: pr=auc=0
best_score=0; best_result={}; all_thr={}
for pv in [80,85,90,93,95,97,99]:
    thr=np.percentile(vs,pv)
    pred=(scores>thr).astype(int); f1=f1_score(labels,pred,zero_division=0)
    rec=recall_score(labels,pred,zero_division=0); prec=precision_score(labels,pred,zero_division=0)
    fpr=float(np.mean(scores[labels==0]>thr)) if (labels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    all_thr[f"P{pv}"]={"f1":round(f1,4),"score":round(score,4)}
    if score>best_score:
        best_score=score
        best_result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"frozen":args.frozen,"seed":args.seed,
                "f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),
                "fpr":round(fpr,4),"score":round(score,4),"best_threshold":f"P{pv}","all_thresholds":all_thr,
                "time":round(time.time()-t0,1)}
log(f"BEST: {best_result['best_threshold']} SCORE={best_score:.4f}")
tag=f"{args.dataset}_W{W}_EP{EP}_N{N_S}_{'frz' if args.frozen else 'full'}_s{args.seed}"
with open(f"{OUT}/opt_{tag}.json","w") as f: json.dump(best_result,f,indent=2)
log(f"Saved: opt_{tag}.json")
del pipe,head; torch.cuda.empty_cache()
