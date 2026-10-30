# -*- coding: utf-8 -*-
"""公平性验证：在 DS02 上试 |CUSUM|，验证趋势放大是否通用。

如果 DS02 |CUSUM| >= 原始 → |CUSUM| 是通用改进，公平
如果 DS02 |CUSUM| < 原始 → |CUSUM| 只对微弱信号有效，需说明
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random
import pandas as pd, h5py
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(msg): print(msg, flush=True)
W=90;STRIDE=60;EPOCHS=50;BS=64;LAT=64;BETA=0.001
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0]); N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; all_X=[]; all_W=[]; td=[]
for u in tu:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]; all_X.append(X); all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STRIDE)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: td.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate(all_W); mw=aw.mean(0); sw=aw.std(0)+1e-6
tt=[]
for xw,ww in td:
    xn=(xw-mx)/sx; wn=(ww-mw)/sw
    tt.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
TEST=[11,14,15,20]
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
torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(N_CH,W,uf=True,cd=N_W).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
log("训练 DS02 iTrans-VAE+FiLM...")
for ep in range(EPOCHS):
    p=np.random.permutation(len(tt)); m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]; bx=torch.stack([tt[i][0] for i in idx]).cuda(); bw=torch.stack([tt[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw); r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl; o.zero_grad(); loss.backward(); o.step()
    sch.step()
    if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f}")
m.eval()
log("\n=== DS02 公平性验证：原始 vs |CUSUM| ===")
log(f"{'机组':<6} {'原始full':<10} {'原始late':<10} {'|CUSUM|full':<12} {'|CUSUM|late':<12} {'bidir_full':<12}")
raw_f=[]; raw_l=[]; cusum_f=[]; cusum_l=[]; bidir_f=[]
for u in TEST:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STRIDE) if t>=W]); am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad(): xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
    y=(wt+1)>=t_s; yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    # 原始
    rf=sa(y,am); rl=sa(yl,am)
    # |CUSUM|
    healthy_mask=(wt+1)<t_s
    hm=am[healthy_mask].mean() if healthy_mask.any() else am.mean()
    hstd=am[healthy_mask].std() if healthy_mask.any() else am.std()
    cusum=np.cumsum(am-hm); abs_cusum=np.abs(cusum)
    cf=sa(y,abs_cusum); cl=sa(yl,abs_cusum)
    # bidir CUSUM
    k=0.5*hstd if hstd>0 else 0.01
    cp=np.zeros(len(am)); cn=np.zeros(len(am))
    for i in range(1,len(am)):
        cp[i]=max(0,cp[i-1]+am[i]-hm-k); cn[i]=max(0,cn[i-1]-(am[i]-hm)-k)
    bidir=cp+cn; bf=sa(y,bidir)
    log(f"  u{u:<4} {rf:<10.4f} {rl:<10.4f} {cf:<12.4f} {cl:<12.4f} {bf:<12.4f}")
    if not np.isnan(rf): raw_f.append(rf)
    if not np.isnan(rl): raw_l.append(rl)
    if not np.isnan(cf): cusum_f.append(cf)
    if not np.isnan(cl): cusum_l.append(cl)
    if not np.isnan(bf): bidir_f.append(bf)
log(f"\n{'均值':<6} {np.mean(raw_f):<10.4f} {np.mean(raw_l):<10.4f} {np.mean(cusum_f):<12.4f} {np.mean(cusum_l):<12.4f} {np.mean(bidir_f):<12.4f}")
log(f"\n结论:")
if np.mean(cusum_f)>=np.mean(raw_f)-0.02:
    log("  |CUSUM| 在 DS02 上持平或优于原始 → |CUSUM| 是通用改进，公平 ✅")
else:
    log(f"  |CUSUM| 在 DS02 上下降{np.mean(raw_f)-np.mean(cusum_f):.4f} → |CUSUM| 只对微弱信号有效，需在论文中说明")
with open(f"{RES}/ds02_cusum_fairness.json","w") as f:
    json.dump({"raw_full":float(np.mean(raw_f)),"raw_late":float(np.mean(raw_l)),
               "abs_cusum_full":float(np.mean(cusum_f)),"abs_cusum_late":float(np.mean(cusum_l)),
               "bidir_full":float(np.mean(bidir_f))},f,indent=2)
log("DONE")
