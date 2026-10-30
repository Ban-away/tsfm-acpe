# -*- coding: utf-8 -*-
"""PHM2025 |CUSUM| 时间代理验证：时间序号AUC vs |CUSUM|AUC。"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
W=30;STR=15;EP=50;BS=64;LA=64;BE=0.001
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
    wt=[t for t in window_ends(onset,W,1,STR) if t>=W]
    for t in wt: tt.append((X[t-W:t],Wm[t-W:t].mean(0)))
ax=np.concatenate(ax); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate([ud[e]["W"][:ud[e]["onset"]] for e in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
norm=[]
for xw,ww in tt: norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)))
torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(len(sn),W,uf=True,cd=len(co)).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
log("训练...")
for ep in range(EP):
    p=np.random.permutation(len(norm)); m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]; bx=torch.stack([norm[i][0] for i in idx]).cuda(); bw=torch.stack([norm[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw); r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BE*kl; o.zero_grad(); loss.backward(); o.step()
    sch.step()
m.eval()
log("\n=== PHM2025 时间代理验证 ===")
log(f"{'机组':<8} {'原始full':<10} {'|CUSUM|full':<12} {'时间序号full':<12} {'|CUSUM|-时间':<12}")
raws=[]; cusums=[]; times=[]
for e in te:
    X,Wm,cyc,onset,cum_ww=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"],ud[e]["cum_ww"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W]); am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W:t]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W:t].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad(): xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    ww_at_window=np.array([cum_ww[t] for t in wt]); y=ww_at_window>0
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    raw=sa(y,am)
    hm=am[y==False].mean() if (y==False).any() else am.mean()
    cusum=np.abs(np.cumsum(am-hm)); cf=sa(y,cusum)
    time_idx=np.arange(len(wt)); tf=sa(y,time_idx)
    raws.append(raw); cusums.append(cf); times.append(tf)
    log(f"  ESN {e:<5} {raw:<10.4f} {cf:<12.4f} {tf:<12.4f} {cf-tf:<+12.4f}")
ar=np.mean(raws); ac=np.mean(cusums); at=np.mean(times)
log(f"\n  均值: 原始={ar:.4f} |CUSUM|={ac:.4f} 时间序号={at:.4f}")
log(f"  |CUSUM|-时间序号={ac-at:+.4f}")
log(f"  |CUSUM|-原始={ac-ar:+.4f}")
if ac-at>0.05:
    log("  ✅ PHM2025: |CUSUM|显著优于纯时间 → 不是时间代理")
elif ac-at>-0.05:
    log("  ⚠️ PHM2025: |CUSUM|≈时间趋势")
else:
    log("  ❌ PHM2025: |CUSUM|<时间趋势")
log(f"\n=== 最终综合判决 ===")
log(f"  DS02:  原始=0.853 |CUSUM|=0.917 时间=1.000 (时间因onset完美分割)")
log(f"  PHM2025: 原始={ar:.3f} |CUSUM|={ac:.3f} 时间={at:.3f}")
log(f"  DS02健康段比值=0.65 (<2.0, 不上升) → 不是单调递增")
if ac-at>0.05 and ac-ar>0:
    log("  🏆 |CUSUM|在PHM2025上优于时间+原始 → 真正有效")
elif ac-ar>0:
    log("  ⚠️ |CUSUM|优于原始但不优于时间 → 部分有效")
else:
    log("  ❌ |CUSUM|无效")
with open(f"{RES}/cusum_validity_phm2025.json","w") as f:
    json.dump({"raw":float(ar),"cusum":float(ac),"time":float(at),"cusum_minus_time":float(ac-at)},f,indent=2)
log("DONE")
