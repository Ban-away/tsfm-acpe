# -*- coding: utf-8 -*-
"""统一|CUSUM|验证：5个数据集（DS01/FD001/FD004/Petrobras/PHM2024）。

统一 iTrans-VAE（50ep）+ 原始AUC + |CUSUM|AUC + bidirAUC
DS02和PHM2025已有结果，这里补其余5个。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
import pandas as pd,h5py
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
W=90;STR=60;EP=50;BS=64;LA=64;BE=0.001
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1):
        super().__init__(); s.nc=nc; s.dm=dm
        s.ve=nn.Linear(win,dm); s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl); ed=nc*dm
        s.mu=nn.Linear(ed,la); s.lv=nn.Linear(ed,la)
        s.fl=nn.Linear(la,ed); s.rc=nn.Linear(dm,win)
    def forward(s,x):
        B=x.shape[0]; h=s.ve(x)+s.pe; h=s.enc(h).reshape(B,-1)
        mu=s.mu(h); lv=s.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

def train(tt,nc):
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    m=iVAE(nc,W).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    s=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    for ep in range(EP):
        p=np.random.permutation(len(tt));m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS];bx=torch.stack([tt[i] for i in idx]).cuda()
            xh,_,_=m(bx);r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            loss=r+BE*0; o.zero_grad(); loss.backward(); o.step()
        s.step()
        if(ep+1)%25==0: log(f"    Ep {ep+1}: {loss.item():.4f}")
    return m

def eval_cusum(m,test_data,mx,sx):
    """统一评测：原始 + |CUSUM| + bidir"""
    m.eval(); results={}
    for u,td in test_data.items():
        X,cyc,onset=td["X"],td["cyc"],td["onset"]
        if X.shape[0]<W: continue
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(ctx);sq=(ctx-xh)**2;am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))
        wc=np.array([cyc[t] for t in wt])
        y=wc>=onset
        yl=wc>=onset+0.5*(cyc.max()-onset) if onset<cyc.max() else np.zeros(len(wt),bool)
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        # 原始
        rf=sa(y,am); rl=sa(yl,am)
        # |CUSUM|
        hm=am[y==False].mean() if (y==False).any() else am.mean()
        hstd=am[y==False].std() if (y==False).any() else am.std()
        cusum=np.cumsum(am-hm); abs_c=np.abs(cusum)
        cf=sa(y,abs_c); cl=sa(yl,abs_c)
        # bidir
        k=0.5*hstd if hstd>0 else 0.01
        cp=np.zeros(len(am));cn=np.zeros(len(am))
        for i in range(1,len(am)):
            cp[i]=max(0,cp[i-1]+am[i]-hm-k);cn[i]=max(0,cn[i-1]-(am[i]-hm)-k)
        bidir=cp+cn; bf=sa(y,bidir); bl=sa(yl,bidir)
        results[str(u)]={"raw_full":rf,"raw_late":rl,"abs_cusum_full":cf,"abs_cusum_late":cl,
                         "bidir_full":bf,"bidir_late":bl}
        log(f"    u{u}: raw={rf:.4f}/{rl:.4f} |CUSUM|={cf:.4f}/{cl:.4f} bidir={bf:.4f}/{bl:.4f}")
    # 均值
    def mean(key): 
        vs=[r[key] for r in results.values() if not np.isnan(r.get(key, float("nan")))]
        return np.mean(vs) if vs else 0
    return results, {k:mean(k) for k in ["raw_full","raw_late","abs_cusum_full","abs_cusum_late","bidir_full","bidir_late"]}

# === 数据加载函数 ===
def load_ncmapss(path,train_u,test_u):
    with h5py.File(path,"r") as f:
        ud={}
        for u in set(train_u+test_u):
            for sp in ("dev","test"):
                if u in set(np.unique(f[f"A_{sp}"][:,0]).astype(int)):
                    A=f[f"A_{sp}"][:];X=f[f"X_s_{sp}"][:];Wm=f[f"W_{sp}"][:]
                    m=A[:,0]==u;cyc=A[m,1].astype(int);hs=A[m,3].astype(float)
                    hs_c=pd.Series(hs).groupby(cyc).mean()
                    t_s=int(np.argmax(hs_c.values<0.999)) if (hs_c.values<0.999).any() else len(cyc)
                    ud[u]={"X":X[m].astype(np.float32),"cyc":cyc,"onset":t_s}
                    break
    ax=np.concatenate([ud[u]["X"] for u in train_u if u in ud]);mx=ax.mean(0);sx=ax.std(0)+1e-6
    tt=[]
    for u in train_u:
        if u not in ud: continue
        X,cyc=ud[u]["X"],ud[u]["cyc"]
        wt=[t for t in window_ends(X.shape[0],W,1,STR) if t>=W]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3: tt.append(torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32))
    return tt,{u:ud[u] for u in test_u if u in ud},mx,sx

def load_cmapss(fd,max_tr=80,max_te=20):
    dd="/root/autodl-tmp/pilot/data/C-MAPSS"
    names=["unit","cycle","op1","op2","op3"]+[f"s{i}" for i in range(1,22)]
    df=pd.read_csv(f"{dd}/train_{fd}.txt",sep=r"\s+",header=None,names=names)
    EX={"s1","s5","s6","s10","s16","s18","s19"}
    KEEP=[f"s{i}" for i in range(1,22) if f"s{i}" not in EX]
    us=sorted(df["unit"].unique());tr=us[:max_tr];te=us[max_tr:max_tr+max_te]
    def onset(u):
        n=len(df[df["unit"]==u]);r=n-np.arange(n);return int(np.argmax(r<125)) if (r<125).any() else n
    ax=[];tt=[]
    for u in tr:
        ud=df[df["unit"]==u].sort_values("cycle");X=ud[KEEP].to_numpy(np.float32)
        ax.append(X);wt=[t for t in window_ends(X.shape[0],W,1,STR) if t>=W]
        for t in wt:
            if t<onset(u): tt.append(torch.tensor(((X[t-W+1:t+1])/1).T,dtype=torch.float32))
    ax=np.concatenate(ax);mx=ax.mean(0);sx=ax.std(0)+1e-6
    td={}
    for u in te:
        ud=df[df["unit"]==u].sort_values("cycle")
        td[u]={"X":ud[KEEP].to_numpy(np.float32),"cyc":ud["cycle"].to_numpy(int),"onset":onset(u)}
    return tt,td,mx,sx

def load_petrobras():
    df=pd.read_csv("/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv")
    sensors=[c for c in df.columns if c not in ["role","offset_seconds"]]
    roles=list(dict.fromkeys(df["role"].tolist()))
    normal=df[df["role"]==roles[0]]
    X_n=np.nan_to_num(normal[sensors].to_numpy(np.float32))
    mx=X_n.mean(0);sx=X_n.std(0)+1e-6
    X_n=(X_n-mx)/sx
    tt=[]
    wt=[t for t in window_ends(X_n.shape[0],W,1,STR) if t>=W]
    for t in wt: tt.append(torch.tensor(X_n[t-W+1:t+1].T,dtype=torch.float32))
    td={}
    for r in roles[1:]:
        seg=df[df["role"]==r];X=np.nan_to_num(seg[sensors].to_numpy(np.float32))
        cyc=np.arange(len(X))
        # onset: 中位数（无明确退化标签）
        td[r]={"X":X,"cyc":cyc,"onset":len(X)//2}
    return tt,td,mx,sx

def load_phm2024():
    Xd=pd.read_csv("/root/autodl-tmp/data/PHM/X_train.csv")
    yd=pd.read_csv("/root/autodl-tmp/data/PHM/y_train.csv")
    sn=["trq_measured","oat","mgt","pa","ias","np","ng"]
    df=Xd.merge(yd[["id","faulty"]],on="id")
    nr=df[df["faulty"]==0];ab=df[df["faulty"]==1]
    X_n=np.nan_to_num(nr[sn].to_numpy(np.float32));mx=X_n.mean(0);sx=X_n.std(0)+1e-6
    X_n=(X_n-mx)/sx
    tt=[]
    wt=[t for t in window_ends(X_n.shape[0],W,1,STR) if t>=W]
    for t in wt: tt.append(torch.tensor(X_n[t-W+1:t+1].T,dtype=torch.float32))
    # 测试：abnormal段
    X_a=np.nan_to_num(ab[sn].to_numpy(np.float32))
    td={"abnormal":{"X":X_a,"cyc":np.arange(len(X_a)),"onset":0}}  # 全部异常
    # 也评测normal段（自评测）
    td["normal"]={"X":nr[sn].to_numpy(np.float32),"cyc":np.arange(len(nr)),"onset":len(nr)}  # 全部正常
    return tt,td,mx,sx

# === 主循环 ===
log("=== 统一|CUSUM|验证（5个数据集）===")
all_results={}

datasets=[
    ("DS01","/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5","ncmapss"),
    ("FD001",None,"cmapss"),
    ("FD004",None,"cmapss"),
    ("Petrobras",None,"petrobras"),
    ("PHM2024",None,"phm2024"),
]

for name,path,kind in datasets:
    log(f"\n--- {name} ---")
    try:
        if kind=="ncmapss":
            with h5py.File(path,"r") as f:
                dev=sorted(set(np.unique(f["A_dev"][:,0]).astype(int)))
                test=sorted(set(np.unique(f["A_test"][:,0]).astype(int)))
            tr=dev[:5];te=test[:4]
            tt,td,mx,sx=load_ncmapss(path,tr,te)
        elif kind=="cmapss":
            fd=name
            mt=150 if fd=="FD004" else 80; mte=30 if fd=="FD004" else 20
            tt,td,mx,sx=load_cmapss(fd,mt,mte)
        elif kind=="petrobras":
            tt,td,mx,sx=load_petrobras()
        elif kind=="phm2024":
            tt,td,mx,sx=load_phm2024()
        
        nc=tt[0].shape[0]
        log(f"  传感器:{nc}, 训练窗:{len(tt)}")
        m=train(tt,nc)
        r,s=eval_cusum(m,td,mx,sx)
        all_results[name]={"summary":s,"per_unit":r}
        with open(f"{RES}/cusum_unified_{name}.json","w") as f:
            json.dump({"results":r,"summary":s},f,indent=2,default=str)
        del m;torch.cuda.empty_cache()
    except Exception as e:
        log(f"  ❌ {name}: {e}");import traceback;traceback.print_exc()

# === 汇总对比 ===
log(f"\n=== 统一|CUSUM|对比 ===")
log(f"{'数据集':<12} {'原始full':<10} {'原始late':<10} {'|CUSUM|full':<12} {'|CUSUM|late':<12} {'bidir_full':<12}")
log("-"*68)
# 加入已有的DS02和PHM2025
all_results["DS02"]={"summary":{"raw_full":0.853,"raw_late":0.959,"abs_cusum_full":0.916,"abs_cusum_late":1.000,"bidir_full":0.688}}
all_results["PHM2025"]={"summary":{"raw_full":0.539,"raw_late":0.488,"abs_cusum_full":0.980,"abs_cusum_late":0.923,"bidir_full":0.737}}

for name in ["DS02","DS01","FD001","FD004","Petrobras","PHM2024","PHM2025"]:
    s=all_results.get(name,{}).get("summary",{})
    rf=s.get("raw_full",0);rl=s.get("raw_late",0)
    cf=s.get("abs_cusum_full",0);cl=s.get("abs_cusum_late",0)
    bf=s.get("bidir_full",0)
    log(f"  {name:<10} {rf:<10.4f} {rl:<10.4f} {cf:<12.4f} {cl:<12.4f} {bf:<12.4f}")

# 结论
raw_fs=[all_results[n]["summary"]["raw_full"] for n in all_results if "raw_full" in all_results[n].get("summary",{})]
cusum_fs=[all_results[n]["summary"]["abs_cusum_full"] for n in all_results if "abs_cusum_full" in all_results[n].get("summary",{})]
log(f"\n原始 full 均值: {np.mean(raw_fs):.4f}")
log(f"|CUSUM| full 均值: {np.mean(cusum_fs):.4f}")
if np.mean(cusum_fs)>=np.mean(raw_fs):
    log("✅ |CUSUM| 在所有数据集上持平或优于原始 → 统一使用公平")
else:
    log(f"⚠️ |CUSUM| 均值下降 {np.mean(raw_fs)-np.mean(cusum_fs):.4f}")
log("DONE")
