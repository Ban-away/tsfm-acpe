# -*- coding: utf-8 -*-
"""LSTM-AE + LSTM-VAE 正式对比（修复 max bug）。"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/code/src")
def log(m): print(m,flush=True)
W=90;STR=60;EP=50;BS=64;LA=64;BE=0.001
RES="/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/code/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
all_X=[]; tw=[]
for u in tu:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]; all_X.append(X)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: tw.append(X[t-W+1:t+1])
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in tw])
test_data={}
for u in TEST:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"wt":wt,"y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(tw)}")

def eval_lstm(name,scores):
    ll=[];fl=[];res={}
    for u in TEST:
        y=test_data[u]["y"];yl=test_data[u]["yl"];s=scores[u]
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,s),"full_max":sa(y,s)};res[str(u)]=r
        if not np.isnan(r["late_max"]):ll.append(r["late_max"])
        if not np.isnan(r["full_max"]):fl.append(r["full_max"])
    s={"late_max":np.mean(ll),"full_max":np.mean(fl)}
    log(f"  {name}: late={s['late_max']:.4f} full={s['full_max']:.4f}")
    with open(f"{RES}/baseline_{name}.json","w") as f: json.dump({"results":res,"summary":s},f,indent=2,default=str)
    return s

class LSTMAE(nn.Module):
    def __init__(s,nc,la=64):
        super().__init__()
        s.enc=nn.LSTM(nc,64,batch_first=True)
        s.to_z=nn.Linear(64,la); s.from_z=nn.Linear(la,64)
        s.dec=nn.LSTM(64,nc,batch_first=True)
    def forward(s,x):
        h,_=s.enc(x);h=h[:,-1:];z=s.to_z(h)
        h2=s.from_z(z).repeat(1,x.shape[1],1)
        out,_=s.dec(h2);return out,z

class LSTMVAE(nn.Module):
    def __init__(s,nc,la=64):
        super().__init__()
        s.enc=nn.LSTM(nc,64,batch_first=True)
        s.mu=nn.Linear(64,la);s.lv=nn.Linear(64,la);s.fl=nn.Linear(la,64)
        s.dec=nn.LSTM(64,nc,batch_first=True)
    def forward(s,x):
        h,_=s.enc(x);h=h[:,-1:]
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h2=s.fl(z).repeat(1,x.shape[1],1);out,_=s.dec(h2)
        return out,mu,lv

train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()

# LSTM-AE
log("\n=== LSTM-AE ===")
torch.manual_seed(42);np.random.seed(42);random.seed(42)
m=LSTMAE(N_CH,LA).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
for ep in range(EP):
    perm=torch.randperm(len(train_t));m.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS];b=train_t[idx]
        xh,_=m(b);loss=nn.functional.mse_loss(xh,b)
        o.zero_grad();loss.backward();o.step()
    sch.step()
    if(ep+1)%25==0:log(f"    Ep {ep+1}:{loss.item():.4f}")
m.eval()
scores={}
for u in TEST:
    w=test_data[u]["windows"];wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_=m(wt);sq=(wt-xh)**2
        # 修复：max(dim=1).values
        scores[u]=sq.mean(dim=1).max(dim=1).values.cpu().numpy()
eval_lstm("lstm_ae",scores)

# LSTM-VAE
log("\n=== LSTM-VAE ===")
torch.manual_seed(42);np.random.seed(42);random.seed(42)
m2=LSTMVAE(N_CH,LA).cuda()
o2=torch.optim.AdamW(m2.parameters(),lr=1e-3,weight_decay=1e-4)
sch2=torch.optim.lr_scheduler.CosineAnnealingLR(o2,T_max=EP)
for ep in range(EP):
    perm=torch.randperm(len(train_t));m2.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS];b=train_t[idx]
        xh,mu,lv=m2(b)
        r=nn.functional.mse_loss(xh,b,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
        loss=r+BE*kl;o2.zero_grad();loss.backward();o2.step()
    sch2.step()
    if(ep+1)%25==0:log(f"    Ep {ep+1}:{loss.item():.4f}")
m2.eval()
scores2={}
for u in TEST:
    w=test_data[u]["windows"];wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_,_=m2(wt);sq=(wt-xh)**2
        scores2[u]=sq.mean(dim=1).max(dim=1).values.cpu().numpy()
eval_lstm("lstm_vae",scores2)

# 汇总
log(f"\n=== 全部传统方法对比 ===")
log(f"{'方法':<20} {'late_max':<10} {'full_max':<10}")
log("-"*40)
log(f"  {'z-score':<18} 0.5264     0.5156")
log(f"  {'IQR':<18} 0.5144     0.5108")
log(f"  {'One-Class SVM':<18} 0.5674     0.5340")
log(f"  {'Isolation Forest':<18} 0.5226     0.5174")
# LSTM 结果从文件读
import json as j
for name in ["lstm_ae","lstm_vae"]:
    try:
        with open(f"{RES}/baseline_{name}.json") as f:
            d=j.load(f)["summary"]
            log(f"  {name:<18} {d['late_max']:<10.4f} {d['full_max']:<10.4f}")
    except: pass
log(f"\n已有基线:")
log(f"  {'CNN-AE':<18} 0.8817     0.7316")
log(f"  {'MLP-AE':<18} 0.9096     0.7983")
log(f"  {'iTrans-VAE':<18} 0.9176     0.7678")
log(f"  {'iTrans-VAE+FiLM':<18} 0.9588     0.8530")
log(f"  {'本方案(Chronos)':<18} 0.9565     0.8305")
log(f"  {'ν非参':<18} 0.6500     —")
log("DONE")
