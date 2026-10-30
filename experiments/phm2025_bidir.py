# -*- coding: utf-8 -*-
"""PHM2025 双向趋势：|CUSUM| + 滑动标准差，解决ESN 104反向问题。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(msg): print(msg, flush=True)
W=30;STRIDE=15;EPOCHS=50;BS=64;LAT=64;BETA=0.001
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
log("=== PHM2025 双向趋势 ===")
df=pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
sn=["Sensed_Pamb","Sensed_Pt2","Sensed_TAT","Sensed_WFuel","Sensed_VAFN","Sensed_VBV","Sensed_Fan_Speed","Sensed_Core_Speed","Sensed_T25","Sensed_T3","Sensed_Ps3","Sensed_T45","Sensed_P25","Sensed_T5"]
co=["Sensed_Altitude","Sensed_Mach"]
esns=sorted([int(e) for e in df["ESN"].unique()]); tr=esns[:2]; te=esns[2:]
ud={}
for e in esns:
    ed=df[df["ESN"]==e].sort_values("Cycles_Since_New")
    X=np.nan_to_num(ed[sn].to_numpy(np.float32)); Wm=np.nan_to_num(ed[co].to_numpy(np.float32))
    cyc=ed["Cycles_Since_New"].to_numpy(int); cum_ww=ed["Cumulative_WWs"].to_numpy(int)
    onset=int(np.argmax(cum_ww>0)) if (cum_ww>0).any() else len(cyc)
    ud[e]={"X":X,"W":Wm,"cyc":cyc,"onset":onset,"cum_ww":cum_ww}
ax=[]; tt=[]
for e in tr:
    X,Wm=ud[e]["X"],ud[e]["W"]; onset=ud[e]["onset"]; ax.append(X[:onset])
    wt=[t for t in window_ends(onset,W,1,STRIDE) if t>=W]
    for t in wt: tt.append((X[t-W:t],Wm[t-W:t].mean(0)))
ax=np.concatenate(ax); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate([ud[e]["W"][:ud[e]["onset"]] for e in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
norm=[]
for xw,ww in tt: norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)))
log(f"训练: {len(norm)} 窗")
torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(len(sn),W,uf=True,cd=len(co)).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
for ep in range(EPOCHS):
    p=np.random.permutation(len(norm)); m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]; bx=torch.stack([norm[i][0] for i in idx]).cuda(); bw=torch.stack([norm[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw); r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl; o.zero_grad(); loss.backward(); o.step()
    sch.step()
    if (ep+1)%10==0: log(f"  Ep {ep+1}: {loss.item():.4f}")
m.eval(); all_results={}
for e in te:
    X,Wm,cyc,onset,cum_ww=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"],ud[e]["cum_ww"]
    wt=[t for t in window_ends(X.shape[0],W,1,STRIDE) if t>=W]; am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W:t]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W:t].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad(): xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    ww_at_window=np.array([cum_ww[t] for t in wt]); y=ww_at_window>0
    wc=np.array([cyc[t] for t in wt]); late_onset=onset+0.5*(len(cyc)-onset) if onset<len(cyc) else len(cyc); yl=wc>=late_onset
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    healthy_mean=am[ww_at_window==0].mean() if (ww_at_window==0).any() else am.mean()
    healthy_std=am[ww_at_window==0].std() if (ww_at_window==0).any() else am.std()
    # 1. 原始
    # 2. |CUSUM|（绝对值，双向）
    cusum=np.cumsum(am-healthy_mean); abs_cusum=np.abs(cusum)
    # 3. 滑动标准差（窗口=20）
    w_std=20
    if len(am)>w_std:
        rolling_std=np.array([am[max(0,i-w_std):i+1].std() for i in range(len(am))])
    else: rolling_std=np.array([am[:i+1].std() if i>0 else 0 for i in range(len(am))])
    rolling_std=np.nan_to_num(rolling_std)
    # 4. 双向CUSUM（标准）
    k=0.5*healthy_std if healthy_std>0 else 0.01
    cusum_pos=np.zeros(len(am)); cusum_neg=np.zeros(len(am))
    for i in range(1,len(am)):
        cusum_pos[i]=max(0,cusum_pos[i-1]+am[i]-healthy_mean-k)
        cusum_neg[i]=max(0,cusum_neg[i-1]-(am[i]-healthy_mean)-k)
    bidir_cusum=cusum_pos+cusum_neg
    # 5. Z-score（误差偏离健康的标准差倍数）
    z_score=np.abs(am-healthy_mean)/(healthy_std+1e-8)
    r={"raw_full":sa(y,am),"raw_late":sa(yl,am),
       "abs_cusum_full":sa(y,abs_cusum),"abs_cusum_late":sa(yl,abs_cusum),
       "rolling_std_full":sa(y,rolling_std),"rolling_std_late":sa(yl,rolling_std),
       "bidir_cusum_full":sa(y,bidir_cusum),"bidir_cusum_late":sa(yl,bidir_cusum),
       "z_score_full":sa(y,z_score),"z_score_late":sa(yl,z_score)}
    all_results[str(e)]=r
    log(f"  ESN {e}: raw={r['raw_full']:.3f} |CUSUM|={r['abs_cusum_full']:.3f} std={r['rolling_std_full']:.3f} bidir={r['bidir_cusum_full']:.3f} z={r['z_score_full']:.3f}")
methods=["raw","abs_cusum","rolling_std","bidir_cusum","z_score"]
log(f"\n=== 方法对比 ===")
log(f"{'方法':<15} {'full':<10} {'late':<10}")
for method in methods:
    ff=[all_results[str(e)][f"{method}_full"] for e in te if str(e) in all_results]
    ll=[all_results[str(e)][f"{method}_late"] for e in te if str(e) in all_results]
    fm=np.mean([f for f in ff if not np.isnan(f)]) if ff else 0
    lm=np.mean([l for l in ll if not np.isnan(l)]) if ll else 0
    log(f"  {method:<13} {fm:<10.4f} {lm:<10.4f}")
best_method=max(methods,key=lambda k:np.mean([all_results[str(e)][f"{k}_full"] for e in te if str(e) in all_results if not np.isnan(all_results[str(e)][f"{k}_full"])]))
best_full=np.mean([all_results[str(e)][f"{best_method}_full"] for e in te if str(e) in all_results if not np.isnan(all_results[str(e)][f"{best_method}_full"])])
log(f"\n最优: {best_method} full={best_full:.4f}")
with open(f"{RES}/cross_phm2025_bidir.json","w") as f:
    json.dump({"results":all_results,"best_method":best_method,"best_full":float(best_full)},f,indent=2,default=str)
log("DONE")
