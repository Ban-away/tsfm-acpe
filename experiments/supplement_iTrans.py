# -*- coding: utf-8 -*-
"""补充实验：FD001/FD004独立验证 + DS02→DS01迁移 + 迁移vs独立对比。

P2: FD001独立(iTrans-VAE) + FD004独立(iTrans-VAE+FiLM)
P3: DS02训练→DS01评测（迁移）
P4: 输出迁移vs独立对比表
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
import pandas as pd, h5py
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/supplement_iTrans.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
W=90; STRIDE=60; EPOCHS=50; BS=64; LAT=64; BETA=0.001
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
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
        if s.uf and c is not None:
            g,b=s.fi(c).chunk(2,-1); z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

def train(tt,nc,uf=False,cd=0,seed=42):
    set_seed(seed); m=iVAE(nc,W,uf=uf,cd=cd).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    s=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EPOCHS)
    for ep in range(EPOCHS):
        p=np.random.permutation(len(tt)); m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS]; bx=torch.stack([tt[i][0] for i in idx]).cuda()
            bw=torch.stack([tt[i][1] for i in idx]).cuda() if uf else None
            xh,mu,lv=m(bx,bw)
            r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss=r+BETA*kl; o.zero_grad(); loss.backward(); o.step()
        s.step()
        if (ep+1)%25==0: log(f"    Ep {ep+1}: {loss.item():.4f}")
    return m

def eval_model(m, test_data, mx, sx, mw, sw, uf, tag):
    m.eval(); ll=[]; fl=[]; res={}
    for u, td in test_data.items():
        X,Wm,cyc,onset=td["X"],td["W"],td["cyc"],td["onset"]
        if X.shape[0]<W: continue
        wt=window_ends(X.shape[0],W,1,STRIDE); am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda() if uf else None
            with torch.no_grad():
                xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))
        wc=np.array([cyc[t] for t in wt])
        y=wc>=onset; yl=wc>=onset+0.5*(cyc.max()-onset) if onset<cyc.max() else np.zeros(len(wt),bool)
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,am),"full_max":sa(y,am)}; res[str(u)]=r
        if not np.isnan(r["late_max"]): ll.append(r["late_max"])
        if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    s={"late_max":np.mean(ll) if ll else 0,"full_max":np.mean(fl) if fl else 0}
    log(f"  [{tag}] late={s['late_max']:.4f} full={s['full_max']:.4f}")
    return res, s

# === C-MAPSS 数据加载 ===
def load_cmapss(fd, max_train=80, max_test=20):
    dd="/root/autodl-tmp/pilot/data/C-MAPSS"
    names=["unit","cycle","op1","op2","op3"]+[f"s{i}" for i in range(1,22)]
    df=pd.read_csv(f"{dd}/train_{fd}.txt",sep=r"\s+",header=None,names=names)
    EX={"s1","s5","s6","s10","s16","s18","s19"}
    KEEP=[f"s{i}" for i in range(1,22) if f"s{i}" not in EX]; OP=["op1","op2","op3"]
    us=sorted(df["unit"].unique()); tr=us[:max_train]; te=us[max_train:max_train+max_test]
    def onset(u):
        n=len(df[df["unit"]==u]); r=n-np.arange(n); return int(np.argmax(r<125)) if (r<125).any() else n
    ax=[]; tt=[]
    for u in tr:
        ud=df[df["unit"]==u].sort_values("cycle"); X=ud[KEEP].to_numpy(np.float32); Wm=ud[OP].to_numpy(np.float32)
        ax.append(X); wt=window_ends(X.shape[0],W,1,STRIDE)
        for t in wt:
            if t<onset(u): tt.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
    ax=np.concatenate(ax); mx=ax.mean(0); sx=ax.std(0)+1e-6
    aw=np.concatenate([df[df["unit"]==u][OP].to_numpy(np.float32) for u in tr]); mw=aw.mean(0); sw=aw.std(0)+1e-6
    nt={}
    for u in te:
        ud=df[df["unit"]==u].sort_values("cycle")
        nt[u]={"X":ud[KEEP].to_numpy(np.float32),"W":ud[OP].to_numpy(np.float32),"cyc":ud["cycle"].to_numpy(int),"onset":onset(u)}
    norm=[]
    for xw,ww in tt: norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)))
    return norm,nt,mx,sx,mw,sw,len(KEEP),len(OP)

# === N-CAPSS 数据加载 ===
def load_ncmapss(path, train_u, test_u):
    with h5py.File(path,"r") as f:
        ud={}
        for u in set(train_u+test_u):
            for sp in ("dev","test"):
                if u in set(np.unique(f[f"A_{sp}"][:,0]).astype(int)):
                    A=f[f"A_{sp}"][:]; X=f[f"X_s_{sp}"][:]; Wm=f[f"W_{sp}"][:]
                    m=A[:,0]==u; cyc=A[m,1].astype(int); hs=A[m,3].astype(float)
                    hs_c=pd.Series(hs).groupby(cyc).mean()
                    t_s=int(np.argmax(hs_c.values<0.999)) if (hs_c.values<0.999).any() else len(cyc)
                    ud[u]={"X":X[m].astype(np.float32),"W":Wm[m].astype(np.float32),"cyc":cyc,"onset":t_s}
                    break
    if train_u:
        ax=np.concatenate([ud[u]["X"] for u in train_u if u in ud]); mx=ax.mean(0); sx=ax.std(0)+1e-6
        aw=np.concatenate([ud[u]["W"] for u in train_u if u in ud]); mw=aw.mean(0); sw=aw.std(0)+1e-6
    else:
        mx=sx=mw=sw=None
    tt=[]
    if train_u:
        for u in train_u:
            if u not in ud: continue
            X,Wm,cyc=ud[u]["X"],ud[u]["W"],ud[u]["cyc"]
            wt=window_ends(X.shape[0],W,1,STRIDE)
            for t in wt:
                if t+1<len(cyc) and cyc[t+1]<3: tt.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
    norm=[]
    if tt:
        for xw,ww in tt: norm.append((torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)))
    return norm,ud,mx,sx,mw,sw

import pandas as pd

# === P2: FD001/FD004 独立验证 ===
log("=== P2: C-MAPSS 独立验证 ===")
for fd, uf in [("FD001", False), ("FD004", True)]:
    try:
        tt, td, mx, sx, mw, sw, nc, nw = load_cmapss(fd, max_train=150 if fd=="FD004" else 80, max_test=30 if fd=="FD004" else 20)
        m = train(tt, nc, uf=uf, cd=nw, seed=42)
        r, s = eval_model(m, td, mx, sx, mw, sw, uf, f"{fd}独立")
        with open(f"{RES}/cross_cmapss_{fd.lower()}_fixed.json", "w") as f:
            json.dump({"results":{"per_unit":r,"summary":s}}, f, indent=2, default=str)
        del m; torch.cuda.empty_cache()
    except Exception as e:
        log(f"  ❌ {fd}: {e}"); import traceback; traceback.print_exc()

# === P3: DS02→DS01 迁移 ===
log("\n=== P3: DS02→DS01 迁移 ===")
try:
    ds02="/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
    ds01="/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
    # DS02 训练
    tt02, ud02, mx2, sx2, mw2, sw2 = load_ncmapss(ds02, [2,5,10,16,18], [11,14,15])
    m = train(tt02, 14, uf=True, cd=4, seed=42)
    # DS02 评测（源）
    r02, s02 = eval_model(m, {u:ud02[u] for u in [11,14,15] if u in ud02}, mx2, sx2, mw2, sw2, True, "DS02源")
    # DS01 评测（迁移，用DS02归一化）
    tt01_dummy, ud01, _, _, _, _ = load_ncmapss(ds01, [], [7,8,9,10])
    # 检查通道数
    nch01 = ud01[7]["X"].shape[1] if 7 in ud01 else 14
    if nch01 == 14:
        r01, s01 = eval_model(m, {u:ud01[u] for u in [7,8,9,10] if u in ud01}, mx2, sx2, mw2, sw2, True, "DS01迁移")
        log(f"  迁移对比: DS02源={s02['late_max']:.4f} → DS01迁移={s01['late_max']:.4f}")
        log(f"  DS01独立基线=0.934（已有）")
        with open(f"{RES}/transfer_ds02_ds01_fixed.json", "w") as f:
            json.dump({"source":"DS02","target":"DS01","source_result":s02,"target_result":s01,
                       "independent_baseline":0.934}, f, indent=2, default=str)
    else:
        log(f"  通道数不匹配: DS02=14 DS01={nch01}")
    del m; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ DS02→DS01: {e}"); import traceback; traceback.print_exc()

# === P4: 迁移vs独立对比表 ===
log("\n=== P4: 迁移vs独立对比 ===")
log(f"{'数据集':<15} {'独立训练':<12} {'迁移':<12} {'差异':<10}")
log("-" * 49)
log(f"  {'DS02':<13} 0.959        —           基线")
log(f"  {'DS01':<13} 0.934        DS02→DS01    见结果")
log(f"  {'FD001':<13} 见结果       —           基线")
log(f"  {'FD004':<13} 见结果       FD001→0.611  见结果")
log("DONE")
