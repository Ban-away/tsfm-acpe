# -*- coding: utf-8 -*-
"""PHM2025 修复版：onset=Cycles_to_WW<500, W=60, 全部4ESN。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/phm2025_final.log", "a") as f:
        f.write(f"{0}: {msg}\n".format(__import__("time").time()))

W=60; STRIDE=30; EPOCHS=30; BS=64; LAT=64; BETA=0.001
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=2):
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

log("=== PHM2025 最终验证 ===")
df=pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
sn=["Sensed_Pamb","Sensed_Pt2","Sensed_TAT","Sensed_WFuel","Sensed_VAFN","Sensed_VBV",
    "Sensed_Fan_Speed","Sensed_Core_Speed","Sensed_T25","Sensed_T3","Sensed_Ps3",
    "Sensed_T45","Sensed_P25","Sensed_T5"]
co=["Sensed_Altitude","Sensed_Mach"]
esns=sorted(df["ESN"].unique())
log(f"ESN: {esns}, 传感器: {len(sn)}, 工况: {len(co)}")

ud={}
for e in esns:
    ed=df[df["ESN"]==e].sort_values("Cycles_Since_New")
    X=np.nan_to_num(ed[sn].to_numpy(np.float32))
    Wm=np.nan_to_num(ed[co].to_numpy(np.float32))
    cyc=ed["Cycles_Since_New"].to_numpy(int)
    ww=ed["Cycles_to_WW"].to_numpy(int)
    # onset: Cycles_to_WW < 500
    onset=int(np.argmax(ww<500)) if (ww<500).any() else len(cyc)//2
    ud[int(e)]={"X":X,"W":Wm,"cyc":cyc,"onset":onset}
    log(f"  ESN {e}: {len(cyc)} cyc, onset={onset}, 健康段={onset}行")

tr=[101,102]; te=[103,104]

# 训练数据（健康段）
ax=[]; tt=[]
for e in tr:
    X,Wm,cyc,onset=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"]
    ax.append(X[:onset])
    wt=window_ends(onset,W,1,STRIDE)
    for t in wt:
        if t<W: continue
        tt.append((X[t-W:t],Wm[t-W:t].mean(0)))
ax=np.concatenate(ax); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate([ud[e]["W"][:ud[e]["onset"]] for e in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
norm=[]
for xw,ww in tt:
    norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)))
log(f"训练: {len(norm)} 窗 (W={W}, STRIDE={STRIDE})")

if len(norm)<10:
    log("训练窗仍不足，用全部健康段")
    for e in tr:
        X,Wm=ud[e]["X"],ud[e]["W"]; onset=ud[e]["onset"]
        for t in range(W, onset, STRIDE):
            norm.append((torch.tensor(((X[t-W:t]-mx)/sx).T,dtype=torch.float32),
                         torch.tensor((Wm[t-W:t].mean(0)-mw)/sw,dtype=torch.float32)))
    log(f"补充后训练: {len(norm)} 窗")

# 训练
torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(len(sn),W,uf=True,cd=len(co)).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
s=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
for ep in range(EPOCHS):
    p=np.random.permutation(len(norm)); m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]
        bx=torch.stack([norm[i][0] for i in idx]).cuda()
        bw=torch.stack([norm[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw)
        r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
        loss=r+BETA*kl; o.zero_grad(); loss.backward(); o.step()
    s.step()
    if (ep+1)%10==0: log(f"  Ep {ep+1}: {loss.item():.4f}")

# 评测
m.eval(); ll=[]; fl=[]; res={}
for e in te:
    X,Wm,cyc,onset=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"]
    wt=[t for t in window_ends(X.shape[0],W,1,STRIDE) if t>=W]; am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W:t]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W:t].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    wc=np.array([cyc[t] for t in wt])
    y=wc>=onset; yl=wc>=onset+0.5*(cyc.max()-onset) if onset<cyc.max() else np.zeros(len(wt),bool)
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    r={"late_max":sa(yl,am),"full_max":sa(y,am)}; res[str(e)]=r
    if not np.isnan(r["late_max"]): ll.append(r["late_max"])
    if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    log(f"  ESN {e}: late={r['late_max']:.4f} full={r['full_max']:.4f}")

summary={"late_max":np.mean(ll) if ll else 0,"full_max":np.mean(fl) if fl else 0}
log(f"\nPHM2025 最终: late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
with open(f"{RES}/cross_phm2025_final.json","w") as f:
    json.dump({"results":{"per_unit":res,"summary":summary},
               "config":{"W":W,"STRIDE":STRIDE,"onset":"Cycles_to_WW<500","train":tr,"test":te}},f,indent=2,default=str)
log("DONE")
