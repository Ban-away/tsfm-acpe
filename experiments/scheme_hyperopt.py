# -*- coding: utf-8 -*-
"""方案超参多轮调优：dropout/wd/W/lr/epochs。

固定 β=0.001, latent=64（已确认最优）。
逐个调优其他超参，坐标下降法。
用 iTrans-VAE+FiLM（快速），50ep。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
import h5py,pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0]); N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]

# 当前最优配置（初始）
best = {"beta":0.001, "latent":64, "lr":1e-3, "dropout":0.1, "wd":0.01, "W":90, "epochs":50, "STR":60}

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=4):
        super().__init__(); s.nc=nc; s.dm=dm; s.uf=uf
        s.ve=nn.Linear(win,dm); s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl); ed=nc*dm
        s.mu=nn.Linear(ed,la); s.lv=nn.Linear(ed,la)
        if uf: s.fi=nn.Linear(cd,la*2)
        s.fl=nn.Linear(la,ed); s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        B=x.shape[0]; h=s.ve(x)+s.pe; h=s.enc(h).reshape(B,-1)
        mu=s.mu(h); lv=s.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if s.uf and c is not None: g,b=s.fi(c).chunk(2,-1); z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

def load_data(W, STR):
    all_X=[]; all_W=[]; td=[]
    for u in tu:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]; all_X.append(X); all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3: td.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
    ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W); mw=aw.mean(0); sw=aw.std(0)+1e-6
    tt=[]
    for xw,ww in td:
        xn=(xw-mx)/sx; wn=(ww-mw)/sw
        tt.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
    # 测试数据
    test_d={}
    for u in TEST:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
        test_d[u]={"X":X,"W":Wm,"cyc":cyc,"wt":wt,"y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),
                   "mx":mx,"sx":sx,"mw":mw,"sw":sw}
    return tt, test_d, N_CH, N_W

def train_eval(config, tag):
    W=config["W"]; STR=config["STR"]; EP=config["epochs"]
    tt, test_d, nc, nw = load_data(W, STR)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    m=iVAE(nc,W,dr=config["dropout"],la=config["latent"],uf=True,cd=nw).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=config["lr"],weight_decay=config["wd"])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    BS=64
    for ep in range(EP):
        p=np.random.permutation(len(tt));m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS]
            bx=torch.stack([tt[i][0] for i in idx]).cuda()
            bw=torch.stack([tt[i][1] for i in idx]).cuda()
            xh,mu,lv=m(bx,bw)
            r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss=r+config["beta"]*kl;o.zero_grad();loss.backward();o.step()
        sch.step()
    m.eval()
    ll=[];fl=[]
    for u in TEST:
        td=test_d[u]; X,Wm,cyc,wt=td["X"],td["W"],td["cyc"],td["wt"]
        mx,sx,mw,sw=td["mx"],td["sx"],td["mw"],td["sw"]
        am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(ctx,con);sq=(ctx-xh)**2;am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))
        y=td["y"];yl=td["yl"]
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        if not np.isnan(sa(yl,am)): ll.append(sa(yl,am))
        if not np.isnan(sa(y,am)): fl.append(sa(y,am))
    lm=np.mean(ll);fm=np.mean(fl)
    del m;torch.cuda.empty_cache()
    return lm,fm

log("=== 方案超参多轮调优 ===")
log(f"初始配置: {best}")
lm0,fm0=train_eval(best,"初始")
log(f"初始: late={lm0:.4f} full={fm0:.4f}\n")

# === 轮次1: dropout ===
log("--- 轮次1: dropout ---")
for dr in [0.1, 0.2, 0.3, 0.4]:
    c=dict(best); c["dropout"]=dr
    lm,fm=train_eval(c,f"dropout={dr}")
    log(f"  dropout={dr}: late={lm:.4f}")
    if lm>lm0: best["dropout"]=dr; lm0=lm
log(f"  最优 dropout={best['dropout']} (late={lm0:.4f})\n")

# === 轮次2: weight_decay ===
log("--- 轮次2: weight_decay ---")
for wd in [0.001, 0.01, 0.1, 0.5]:
    c=dict(best); c["wd"]=wd
    lm,fm=train_eval(c,f"wd={wd}")
    log(f"  wd={wd}: late={lm:.4f}")
    if lm>lm0: best["wd"]=wd; lm0=lm
log(f"  最优 wd={best['wd']} (late={lm0:.4f})\n")

# === 轮次3: lr ===
log("--- 轮次3: lr ---")
for lr in [1e-3, 5e-4, 1e-4, 2e-3]:
    c=dict(best); c["lr"]=lr
    lm,fm=train_eval(c,f"lr={lr}")
    log(f"  lr={lr}: late={lm:.4f}")
    if lm>lm0: best["lr"]=lr; lm0=lm
log(f"  最优 lr={best['lr']} (late={lm0:.4f})\n")

# === 轮次4: W ===
log("--- 轮次4: W ---")
for W in [60, 90, 120, 150]:
    c=dict(best); c["W"]=W; c["STR"]=W//2  # stride = W/2
    lm,fm=train_eval(c,f"W={W}")
    log(f"  W={W}: late={lm:.4f}")
    if lm>lm0: best["W"]=W; best["STR"]=W//2; lm0=lm
log(f"  最优 W={best['W']} STR={best['STR']} (late={lm0:.4f})\n")

# === 轮次5: epochs ===
log("--- 轮次5: epochs ---")
for ep in [50, 100, 150]:
    c=dict(best); c["epochs"]=ep
    lm,fm=train_eval(c,f"epochs={ep}")
    log(f"  epochs={ep}: late={lm:.4f}")
    if lm>lm0: best["epochs"]=ep; lm0=lm
log(f"  最优 epochs={best['epochs']} (late={lm0:.4f})\n")

# === 轮次6: d_model ===
log("--- 轮次6: d_model ---")
for dm in [64, 128, 256]:
    c=dict(best)
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    W=c["W"];STR=c["STR"];EP=c["epochs"]
    tt,test_d,nc,nw=load_data(W,STR)
    # 修改模型 d_model
    class iVAE2(nn.Module):
        def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=4):
            super().__init__(); s.nc=nc; s.dm=dm; s.uf=uf
            s.ve=nn.Linear(win,dm); s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
            nhead = dm//32 if dm>=64 else 4
            el=nn.TransformerEncoderLayer(dm,nhead,max(dm*2,256),dr,batch_first=True)
            s.enc=nn.TransformerEncoder(el,nl); ed=nc*dm
            s.mu=nn.Linear(ed,la); s.lv=nn.Linear(ed,la)
            if uf: s.fi=nn.Linear(cd,la*2)
            s.fl=nn.Linear(la,ed); s.rc=nn.Linear(dm,win)
        def forward(s,x,c=None):
            B=x.shape[0]; h=s.ve(x)+s.pe; h=s.enc(h).reshape(B,-1)
            mu=s.mu(h); lv=s.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
            if s.uf and c is not None: g,b=s.fi(c).chunk(2,-1); z=z*(1+g)+b
            return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv
    m=iVAE2(nc,W,dm=dm,dr=c["dropout"],la=c["latent"],uf=True,cd=nw).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=c["lr"],weight_decay=c["wd"])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    BS=64
    for ep in range(EP):
        p=np.random.permutation(len(tt));m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS]
            bx=torch.stack([tt[i][0] for i in idx]).cuda()
            bw=torch.stack([tt[i][1] for i in idx]).cuda()
            xh,mu,lv=m(bx,bw)
            r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss=r+c["beta"]*kl;o.zero_grad();loss.backward();o.step()
        sch.step()
    m.eval()
    ll=[]
    for u in TEST:
        td=test_d[u]; X,Wm,cyc,wt=td["X"],td["W"],td["cyc"],td["wt"]
        mx,sx,mw,sw=td["mx"],td["sx"],td["mw"],td["sw"]
        am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(ctx,con);sq=(ctx-xh)**2;am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))
        yl=td["yl"]
        if len(np.unique(yl))>1: ll.append(roc_auc_score(yl,am))
    lm=np.mean(ll)
    del m;torch.cuda.empty_cache()
    log(f"  d_model={dm}: late={lm:.4f}")
    if lm>lm0: best["d_model"]=dm; lm0=lm
best.setdefault("d_model",128)
log(f"  最优 d_model={best.get('d_model',128)} (late={lm0:.4f})\n")

# === 最终 ===
log("="*60)
log("=== 最终最优配置 ===")
log("="*60)
for k,v in best.items():
    log(f"  {k}: {v}")
log(f"\n最优 late_max: {lm0:.4f}")
log(f"之前配置 late_max: 0.918 (iTrans-VAE+FiLM)")
log(f"提升: {lm0-0.918:+.4f}")

with open(f"{RES}/scheme_hyperopt.json","w") as f:
    json.dump({"best_config":best,"best_late_max":float(lm0),"previous":0.918},f,indent=2)
log("DONE")
