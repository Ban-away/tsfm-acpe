# -*- coding: utf-8 -*-
"""PHM2025 精确修复：用Cumulative_WWs==0定义健康段（而非时间中位数）。

之前失败根因：onset=行数中位数(7500)，但Cumulative_WWs从第678行就>0
→ 训练数据包含退化 → 模型学到退化模式 → 无法区分

修复：onset=argmax(Cumulative_WWs>0) → 纯健康段训练
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(msg):
    print(msg, flush=True)
    import time as _t
    with open("/tmp/phm2025_v4.log", "a") as f:
        f.write(f"{_t.time():.0f}: {msg}\n")

W=30; STRIDE=15; EPOCHS=50; BS=64; LAT=64; BETA=0.001
RES="/root/autodl-tmp/code/runs/full_validation"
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

log("=== PHM2025 精确修复（Cumulative_WWs定义健康段）===")
df=pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
sn=["Sensed_Pamb","Sensed_Pt2","Sensed_TAT","Sensed_WFuel","Sensed_VAFN","Sensed_VBV",
    "Sensed_Fan_Speed","Sensed_Core_Speed","Sensed_T25","Sensed_T3","Sensed_Ps3",
    "Sensed_T45","Sensed_P25","Sensed_T5"]
co=["Sensed_Altitude","Sensed_Mach"]
esns=sorted([int(e) for e in df["ESN"].unique()])
tr=esns[:2]; te=esns[2:]

ud={}
for e in esns:
    ed=df[df["ESN"]==e].sort_values("Cycles_Since_New")
    X=np.nan_to_num(ed[sn].to_numpy(np.float32))
    Wm=np.nan_to_num(ed[co].to_numpy(np.float32))
    cyc=ed["Cycles_Since_New"].to_numpy(int)
    cum_ww=ed["Cumulative_WWs"].to_numpy(int)
    n=len(cyc)
    # 精确 onset: 第一个 Cumulative_WWs > 0 的行
    onset=int(np.argmax(cum_ww>0)) if (cum_ww>0).any() else n
    n_healthy=int((cum_ww==0).sum())
    ud[e]={"X":X,"W":Wm,"cyc":cyc,"onset":onset,"n":n,"n_healthy":n_healthy,"cum_ww":cum_ww}
    log(f"  ESN {e}: {n}行, onset={onset}(Cumulative_WWs>0), 健康段={n_healthy}行")

# 训练数据（前2个ESN的纯健康段 Cumulative_WWs==0）
ax=[]; tt=[]
for e in tr:
    X,Wm=ud[e]["X"],ud[e]["W"]; onset=ud[e]["onset"]
    ax.append(X[:onset])
    wt=[t for t in window_ends(onset,W,1,STRIDE) if t>=W]
    for t in wt:
        tt.append((X[t-W:t],Wm[t-W:t].mean(0)))

ax=np.concatenate(ax); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate([ud[e]["W"][:ud[e]["onset"]] for e in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
norm=[]
for xw,ww in tt:
    norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)))
log(f"训练: {len(norm)} 窗 (W={W}, STRIDE={STRIDE}, 纯健康段Cumulative_WWs==0)")

# 训练
torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(len(sn),W,uf=True,cd=len(co)).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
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
    sch.step()
    if (ep+1)%10==0: log(f"  Ep {ep+1}: loss={loss.item():.4f}")

# 评测（后2个ESN全段，用Cumulative_WWs定义标签）
m.eval(); ll=[]; fl=[]; res={}
for e in te:
    X,Wm,cyc,onset,cum_ww=ud[e]["X"],ud[e]["W"],ud[e]["cyc"],ud[e]["onset"],ud[e]["cum_ww"]
    wt=[t for t in window_ends(X.shape[0],W,1,STRIDE) if t>=W]; am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W:t]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W:t].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    # 用 Cumulative_WWs 定义标签（精确退化标签）
    ww_at_window=np.array([cum_ww[t] for t in wt])
    y=ww_at_window>0  # Cumulative_WWs>0 = 退化
    # late = 退化后半段
    if onset < len(cyc):
        late_onset=onset+0.5*(len(cyc)-onset)
        wc=np.array([cyc[t] for t in wt])
        yl=wc>=late_onset
    else:
        yl=np.zeros(len(wt),bool)
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    r={"late_max":sa(yl,am),"full_max":sa(y,am)}; res[str(e)]=r
    if not np.isnan(r["late_max"]): ll.append(r["late_max"])
    if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    log(f"  ESN {e}: late={r['late_max']:.4f} full={r['full_max']:.4f} (健康={int((y==False).sum())} 退化={int((y==True).sum())})")

summary={"late_max":np.mean(ll) if ll else 0,"full_max":np.mean(fl) if fl else 0}
log(f"\nPHM2025 精确修复: late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
log(f"训练窗: {len(norm)}, onset: Cumulative_WWs>0, W={W}")
with open(f"{RES}/cross_phm2025_v4.json","w") as f:
    json.dump({"results":{"per_unit":res,"summary":summary},
               "config":{"W":W,"STRIDE":STRIDE,"onset":"Cumulative_WWs>0","train":tr,"test":te,
                         "train_windows":len(norm)}},f,indent=2,default=str)
log("DONE")
