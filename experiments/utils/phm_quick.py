# -*- coding: utf-8 -*-
"""PHM 快速修复版：NaN填充 + 索引修复。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(msg): print(msg, flush=True)
def set_seed(s): torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)

W=90; STRIDE=60; EPOCHS=30; BS=64; LAT=64; BETA=0.001
RES="/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=False,cd=0):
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

def train(tt,nc,uf=False,cd=0):
    set_seed(42); m=iVAE(nc,W,uf=uf,cd=cd).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    s=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
    for ep in range(EPOCHS):
        p=np.random.permutation(len(tt)); m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS]; bx=torch.stack([tt[i][0] for i in idx]).cuda()
            bw=torch.stack([tt[i][1] for i in idx]).cuda() if uf else None
            xh,_,_=m(bx,bw); r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+_-_**2-_.exp()).sum(1).mean() if False else torch.tensor(0)
            loss=r+BETA*kl; o.zero_grad(); loss.backward(); o.step()
        s.step()
    return m

# PHM2025
log("=== PHM2025 ===")
try:
    df=pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
    sn=["Sensed_Pamb","Sensed_Pt2","Sensed_TAT","Sensed_WFuel","Sensed_VAFN","Sensed_VBV","Sensed_Fan_Speed","Sensed_Core_Speed","Sensed_T25","Sensed_T3","Sensed_Ps3","Sensed_T45","Sensed_P25","Sensed_T5"]
    co=["Sensed_Altitude","Sensed_Mach"]
    esns=sorted(df["ESN"].unique())
    ud={}
    for e in esns:
        ed=df[df["ESN"]==e].sort_values("Cycles_Since_New")
        X=np.nan_to_num(ed[sn].to_numpy(np.float32))  # 修复NaN
        Wm=np.nan_to_num(ed[co].to_numpy(np.float32))
        cyc=ed["Cycles_Since_New"].to_numpy(int)
        cum=ed.get("Cumulative_WWs",pd.Series([0]*len(ed))).to_numpy(int)
        onset=int(np.argmax(cum>0)) if (cum>0).any() else len(cyc)//2
        ud[e]={"X":X,"W":Wm,"cyc":cyc,"onset":onset}
    tr=esns[:len(esns)//2]; te=esns[len(esns)//2:]
    ax=np.concatenate([ud[e]["X"] for e in tr]); mx=ax.mean(0); sx=ax.std(0)+1e-6
    aw=np.concatenate([ud[e]["W"] for e in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
    tt=[]
    for e in tr:
        X,Wm,cyc,onset=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"]
        wt=window_ends(X.shape[0],W,1,STRIDE)
        for t in wt:
            if t<onset: tt.append((torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32),torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32)))
    if len(tt)<10:
        for e in tr:
            X,Wm=ud[e]["X"],ud[e]["W"]; wt=window_ends(X.shape[0],W,1,STRIDE)
            for t in wt: tt.append((torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32),torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32)))
    log(f"  训练:{len(tt)}窗 测试:{te}")
    m=train(tt,len(sn),uf=True,cd=len(co))
    m.eval(); ll=[]; fl=[]; res={}
    for e in te:
        X,Wm,cyc,onset=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"]
        if X.shape[0]<W: continue
        wt=window_ends(X.shape[0],W,1,STRIDE); am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))  # 修复NaN
        wc=np.array([cyc[t] for t in wt])
        y=wc>=onset; yl=wc>=onset+0.5*(cyc.max()-onset) if onset<cyc.max() else np.zeros(len(wt),bool)
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,am),"full_max":sa(y,am)}; res[e]=r
        if not np.isnan(r["late_max"]): ll.append(r["late_max"])
        if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    s={"late_max":np.mean(ll) if ll else 0,"full_max":np.mean(fl) if fl else 0}
    log(f"  PHM2025: late={s['late_max']:.4f} full={s['full_max']:.4f}")
    with open(f"{RES}/cross_phm2025_fixed.json","w") as f: json.dump({"results":{"per_unit":res,"summary":s}},f,indent=2,default=str)
    del m; torch.cuda.empty_cache()
except Exception as e: log(f"  ❌ {e}"); import traceback; traceback.print_exc()

# PHM2024
log("\n=== PHM2024 ===")
try:
    Xd=pd.read_csv("/root/autodl-tmp/data/PHM/X_train.csv")
    yd=pd.read_csv("/root/autodl-tmp/data/PHM/y_train.csv")
    sn=["trq_measured","oat","mgt","pa","ias","np","ng"]
    df=Xd.merge(yd[["id","faulty"]],on="id")
    nr=df[df["faulty"]==0]; ab=df[df["faulty"]==1]
    Xn=np.nan_to_num(nr[sn].to_numpy(np.float32))  # 修复NaN
    mx=Xn.mean(0); sx=Xn.std(0)+1e-6; Xn=(Xn-mx)/sx
    tt=[]
    wt=window_ends(Xn.shape[0],W,1,STRIDE)
    for t in wt: tt.append((torch.tensor(Xn[t-W+1:t+1].T,dtype=torch.float32),None))
    log(f"  正常:{len(nr)} 异常:{len(ab)} 训练窗:{len(tt)}")
    m=train(tt,len(sn),uf=False)
    m.eval()
    # 修复索引：用range(len(tt))而非wt
    ne=[]
    for bi in range(0,len(tt),BS):
        idx=list(range(bi,min(bi+BS,len(tt))))
        batch=torch.stack([tt[i][0] for i in idx]).cuda()
        with torch.no_grad():
            xh,_,_=m(batch); ne.extend(((batch-xh)**2).mean((1,2)).cpu().numpy())
    ne=np.array(ne)
    # 异常
    Xa=np.nan_to_num(ab[sn].to_numpy(np.float32)); Xa=(Xa-mx)/sx
    ae=[]
    if Xa.shape[0]>=W:
        wta=window_ends(Xa.shape[0],W,1,STRIDE)
        for bi in range(0,len(wta),BS):
            wb=wta[bi:bi+BS]
            batch=torch.stack([torch.tensor(Xa[t-W+1:t+1].T,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(batch); ae.extend(((batch-xh)**2).mean((1,2)).cpu().numpy())
        ae=np.array(ae[:len(wta)])
        y=np.concatenate([np.zeros(len(ne)),np.ones(len(ae))])
        sc=np.concatenate([ne,ae])
        auc=roc_auc_score(y,sc) if len(np.unique(y))>1 else float("nan")
        log(f"  PHM2024 AUC: {auc:.4f} 正常:{ne.mean():.4f} 异常:{ae.mean():.4f}")
        with open(f"{RES}/cross_phm2024_fixed.json","w") as f: json.dump({"auc":float(auc),"normal_mean":float(ne.mean()),"abnormal_mean":float(ae.mean())},f,indent=2)
    else: log(f"  异常数据太少({Xa.shape[0]})")
    del m; torch.cuda.empty_cache()
except Exception as e: log(f"  ❌ {e}"); import traceback; traceback.print_exc()
log("DONE")
