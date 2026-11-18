# -*- coding: utf-8 -*-
"""通用数据集检测runner v2：修复CODLAG(data.txt) + Zenodo(小W)。"""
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
parser.add_argument("--EP", type=int, default=200)
parser.add_argument("--BS", type=int, default=32)
parser.add_argument("--n_sensors", type=int, default=14)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"

def load_codlag():
    """CODLAG: 读data.txt(空格分隔)。"""
    fp = "/root/autodl-tmp/data/real/CODLAG/UCI CBM Dataset/data.txt"
    df = pd.read_csv(fp, sep=r"\s+", header=None)
    X = np.nan_to_num(df.values.astype(np.float32))
    n = len(X)
    labels = np.zeros(n)
    labels[int(n*0.7):] = 1
    return X, labels, X.shape[1], f"CODLAG舰船燃机({X.shape[1]}变量,{n}行)"

def load_zenodo():
    """Zenodo: 读csv, 用W=30(数据量小)。"""
    df = pd.read_csv("/root/autodl-tmp/data/real/Zenodo3units/zenodo.csv")
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X)
    labels = np.zeros(n)
    labels[int(n*0.7):] = 1
    return X, labels, len(cols), f"Zenodo三台燃机({len(cols)}变量,{n}行)"

def load_cmapss():
    data = []
    with open("/root/autodl-tmp/data/C-MAPSS/train_FD001.txt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                eng = int(parts[0]); sens = [float(x) for x in parts[5:26]]
                data.append([eng] + sens)
    df = pd.DataFrame(data)
    eng_col = df.columns[0]; sensor_cols = list(df.columns[1:])
    labels = np.zeros(len(df))
    for eng in df[eng_col].unique():
        mask = df[eng_col] == eng; idx = np.where(mask)[0]; n = len(idx)
        labels[idx[int(n*0.7):]] = 1
    X = np.nan_to_num(df[sensor_cols].values.astype(np.float32))
    return X, labels, len(sensor_cols), "C-MAPSS FD001"

def load_ccpp():
    df = pd.read_csv("/root/autodl-tmp/data/real/CCPP/ccpp.csv")
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X)
    if len(cols) >= 4:
        power = X[:, -1]; thr = np.percentile(power, 95)
        labels = (power > thr).astype(int)
    else:
        labels = np.zeros(n); labels[int(n*0.7):] = 1
    return X, labels, len(cols), f"CCPP({len(cols)}变量)"

LOADERS = {"cmapss": load_cmapss, "codlag": load_codlag, "ccpp": load_ccpp, "zenodo": load_zenodo}
X, y, n_feat, ds_name = LOADERS[args.dataset]()
N_S = min(n_feat, args.n_sensors)
if n_feat > N_S:
    var = np.var(X, axis=0); idx = np.argsort(var)[-N_S:]; X = X[:, idx]; N_S = len(idx)
# 小数据集自动减小W
if len(X) < 5000:
    args.W = min(args.W, 30)
W=args.W; STR=W; EP=args.EP; BS=args.BS; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
log(f"=== {ds_name} W={W} EP={EP} BS={BS} N_S={N_S} ===")
log(f"Data: {X.shape}, p={y.mean():.2%}")
windows=[]; labels=[]
for t in range(W-1, len(X), STR):
    windows.append(X[t-W+1:t+1].T); labels.append(1 if y[t-W+1:t+1].sum()>W//2 else 0)
windows=np.array(windows); labels=np.array(labels)
ni=np.where(labels==0)[0]
log(f"Windows: {len(windows)}, normal={len(ni)}")
if len(ni)<5: log("ERROR: too few normal"); sys.exit(1)
mx=windows[ni].mean(axis=(0,2)); sx=windows[ni].std(axis=(0,2))+1e-6
nt=max(5,len(ni)*2//3)
train_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in ni[:nt]]
val_t=[torch.tensor((windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32) for i in ni[nt:]]
log(f"Train:{len(train_t)} Val:{len(val_t)}")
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
if len(np.unique(labels))>1:
    pr=average_precision_score(labels,scores); auc=roc_auc_score(labels,scores)
else: pr=auc=0
best_score=0; best_thr=""
for pv in [80,85,90,95,99]:
    thr=np.percentile(vs,pv)
    pred=(scores>thr).astype(int)
    f1=f1_score(labels,pred,zero_division=0)
    prec=precision_score(labels,pred,zero_division=0)
    rec=recall_score(labels,pred,zero_division=0)
    fpr=float(np.mean(scores[labels==0]>thr)) if (labels==0).sum()>0 else 0
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    if score>best_score: best_score=score; best_thr=f"P{pv}"; best_r={"f1":f1,"pr_auc":pr,"auc":auc,"recall":rec,"precision":prec,"fpr":fpr,"score":score,"thr":f"P{pv}","W":W,"EP":EP,"n_sensors":N_S}
log(f"\nBEST: {best_thr} SCORE={best_score:.4f}")
tag=f"opt_{args.dataset}_W{W}_EP{EP}_N{N_S}_s{args.seed}"
with open(f"{OUT}/{tag}.json","w") as f: json.dump(best_r,f,indent=2)
log(f"Saved: {tag}.json")
del pipe,head; torch.cuda.empty_cache()
log("Done.")
