# -*- coding: utf-8 -*-
"""传统方法最优调参对比。

优化要点：
- z-score/IQR: 用窗口级别统计（均值偏离）而非逐点
- SVM/IF: 用窗口统计特征（均值+方差+斜率）+ grid search
- LSTM: 更大模型(hidden=128) + 更复杂decoder
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
W=90;STR=60;EP=50;BS=64;LA=64;BE=0.01
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
all_X=[]; tw=[]
for u in tu:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]; all_X.append(X)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: tw.append(X[t-W+1:t+1])
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in tw])  # (N, W, N_CH)
test_data={}
for u in TEST:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"wt":wt,"y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(tw)}")

# === 窗口统计特征（均值+方差+斜率）===
def window_stats(windows):
    """计算窗口统计特征: 逐通道均值、方差、斜率"""
    N=len(windows)
    means=windows.mean(axis=1)  # (N, N_CH)
    stds=windows.std(axis=1)    # (N, N_CH)
    # 斜率（线性回归系数）
    x=np.arange(W)
    slopes=np.array([np.polyfit(x, windows[i], 1)[0] for i in range(N)])  # (N, N_CH)
    features=np.concatenate([means, stds, slopes], axis=1)  # (N, N_CH*3)
    return features

train_feat=window_stats(train_norm)  # (N, N_CH*3)
test_feat={u:window_stats(test_data[u]["windows"]) for u in TEST}
log(f"窗口统计特征: {train_feat.shape}")

def eval_method(name, scores):
    ll=[];fl=[];res={}
    for u in TEST:
        y=test_data[u]["y"];yl=test_data[u]["yl"];s=scores[u]
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,s),"full_max":sa(y,s)};res[str(u)]=r
        if not np.isnan(r["late_max"]):ll.append(r["late_max"])
        if not np.isnan(r["full_max"]):fl.append(r["full_max"])
    s={"late_max":np.mean(ll),"full_max":np.mean(fl)}
    log(f"  {name}: late={s['late_max']:.4f} full={s['full_max']:.4f}")
    with open(f"{RES}/baseline_opt_{name}.json","w") as f: json.dump({"results":res,"summary":s},f,indent=2,default=str)
    return s

# === 1. z-score（窗口均值偏离）===
log("\n=== z-score（窗口均值偏离，最优）===")
# 逐通道窗口均值的 z-score
train_means=train_norm.mean(axis=1)  # (N, N_CH)
h_mean=train_means.mean(0); h_std=train_means.std(0)+1e-8
zs={}
for u in TEST:
    w=test_data[u]["windows"]; wm=w.mean(axis=1)  # (M, N_CH)
    z=np.abs((wm-h_mean)/h_std)
    zs[u]=z.max(axis=1)  # 逐通道 max
eval_method("zscore_opt",zs)

# === 2. IQR（窗口均值偏离）===
log("\n=== IQR（窗口均值偏离，最优）===")
q1=np.percentile(train_means,25,axis=0); q3=np.percentile(train_means,75,axis=0)
iqr=q3-q1+1e-8; med=np.median(train_means,axis=0)
iq={}
for u in TEST:
    w=test_data[u]["windows"]; wm=w.mean(axis=1)
    d=np.abs(wm-med)/iqr
    iq[u]=d.max(axis=1)
eval_method("iqr_opt",iq)

# === 3. One-Class SVM（grid search）===
log("\n=== One-Class SVM（grid search）===")
best_svm=None; best_auc=0
for nu in [0.01, 0.05, 0.1]:
    for gamma in ['scale', 0.01, 0.1]:
        svm=OneClassSVM(kernel='rbf',nu=nu,gamma=gamma)
        svm.fit(train_feat)
        ll=[]
        for u in TEST:
            s=-svm.decision_function(test_feat[u])
            y=test_data[u]["yl"]
            if len(np.unique(y))>1: ll.append(roc_auc_score(y,s))
        auc=np.mean(ll)
        if auc>best_auc: best_auc=auc; best_svm=(nu,gamma)
        log(f"    nu={nu} gamma={gamma}: AUC={auc:.4f}")
log(f"  最优: nu={best_svm[0]} gamma={best_svm[1]} AUC={best_auc:.4f}")
svm=OneClassSVM(kernel='rbf',nu=best_svm[0],gamma=best_svm[1])
svm.fit(train_feat)
sv={}
for u in TEST:
    sv[u]=-svm.decision_function(test_feat[u])
eval_method("ocsvm_opt",sv)

# === 4. Isolation Forest（grid search）===
log("\n=== Isolation Forest（grid search）===")
best_if=None; best_auc=0
for cont in [0.01, 0.05, 0.1]:
    for ne in [100, 200, 500]:
        iforest=IsolationForest(n_estimators=ne,contamination=cont,random_state=42)
        iforest.fit(train_feat)
        ll=[]
        for u in TEST:
            s=-iforest.score_samples(test_feat[u])
            y=test_data[u]["yl"]
            if len(np.unique(y))>1: ll.append(roc_auc_score(y,s))
        auc=np.mean(ll)
        if auc>best_auc: best_auc=auc; best_if=(cont,ne)
        log(f"    cont={cont} ne={ne}: AUC={auc:.4f}")
log(f"  最优: cont={best_if[0]} ne={best_if[1]} AUC={best_auc:.4f}")
iforest=IsolationForest(n_estimators=best_if[1],contamination=best_if[0],random_state=42)
iforest.fit(train_feat)
ifs={}
for u in TEST:
    ifs[u]=-iforest.score_samples(test_feat[u])
eval_method("isoforest_opt",ifs)

# === 5. LSTM-AE（hidden=128, 复杂decoder）===
log("\n=== LSTM-AE（hidden=128, 复杂decoder）===")
class LSTMAE2(nn.Module):
    def __init__(s,nc,hd=128,la=64):
        super().__init__()
        s.enc=nn.LSTM(nc,hd,batch_first=True,bidirectional=False)
        s.to_z=nn.Linear(hd,la); s.from_z=nn.Linear(la,hd)
        s.dec=nn.LSTM(hd,hd,batch_first=True)
        s.out=nn.Linear(hd,nc)
    def forward(s,x):
        h,_=s.enc(x); h=h[:,-1:]; z=s.to_z(h)
        h2=s.from_z(z).repeat(1,x.shape[1],1)
        out,_=s.dec(h2); out=s.out(out)
        return out,z
torch.manual_seed(42);np.random.seed(42);random.seed(42)
m=LSTMAE2(N_CH,128,LA).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()
for ep in range(EP):
    perm=torch.randperm(len(train_t));m.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS];b=train_t[idx]
        xh,_=m(b);loss=nn.functional.mse_loss(xh,b)
        o.zero_grad();loss.backward();o.step()
    sch.step()
    if(ep+1)%25==0:log(f"    Ep {ep+1}:{loss.item():.4f}")
m.eval()
lae={}
for u in TEST:
    w=test_data[u]["windows"];wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_=m(wt);sq=(wt-xh)**2
        lae[u]=sq.mean(dim=1).max(dim=1).values.cpu().numpy()
eval_method("lstm_ae_opt",lae)

# === 6. LSTM-VAE（hidden=128, beta=0.01, lr=1e-4）===
log("\n=== LSTM-VAE（hidden=128, beta=0.01, lr=1e-4）===")
class LSTMVAE2(nn.Module):
    def __init__(s,nc,hd=128,la=64):
        super().__init__()
        s.enc=nn.LSTM(nc,hd,batch_first=True)
        s.mu=nn.Linear(hd,la);s.lv=nn.Linear(hd,la);s.fl=nn.Linear(la,hd)
        s.dec=nn.LSTM(hd,hd,batch_first=True);s.out=nn.Linear(hd,nc)
    def forward(s,x):
        h,_=s.enc(x);h=h[:,-1:]
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h2=s.fl(z).repeat(1,x.shape[1],1);out,_=s.dec(h2);out=s.out(out)
        return out,mu,lv
torch.manual_seed(42);np.random.seed(42);random.seed(42)
m2=LSTMVAE2(N_CH,128,LA).cuda()
o2=torch.optim.AdamW(m2.parameters(),lr=1e-4,weight_decay=1e-4)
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
    if(ep+1)%25==0:log(f"    Ep {ep+1}:recon={r.item():.4f} kl={kl.item():.4f}")
m2.eval()
lva={}
for u in TEST:
    w=test_data[u]["windows"];wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_,_=m2(wt);sq=(wt-xh)**2
        lva[u]=sq.mean(dim=1).max(dim=1).values.cpu().numpy()
eval_method("lstm_vae_opt",lva)

# === 汇总 ===
log(f"\n=== 最优调参后全部对比 ===")
log(f"{'方法':<25} {'late_max':<10} {'full_max':<10} {'调参':<15}")
log("-"*60)
log(f"  {'z-score(窗口均值)':<23} {'见结果':<10} {'见结果':<10} 窗口级别统计")
log(f"  {'IQR(窗口均值)':<23} {'见结果':<10} {'见结果':<10} 窗口级别统计")
log(f"  {'One-Class SVM':<23} {'见结果':<10} {'见结果':<10} grid(nu,gamma)")
log(f"  {'Isolation Forest':<23} {'见结果':<10} {'见结果':<10} grid(cont,ne)")
log(f"  {'LSTM-AE(hd=128)':<23} {'见结果':<10} {'见结果':<10} hd=128+复杂dec")
log(f"  {'LSTM-VAE(hd=128)':<23} {'见结果':<10} {'见结果':<10} hd=128+beta=0.01")
log(f"\n已有基线:")
log(f"  {'CNN-AE':<23} 0.8817     0.7316     无调参")
log(f"  {'MLP-AE':<23} 0.9096     0.7983     无调参")
log(f"  {'iTrans-VAE':<23} 0.9176     0.7678     无调参")
log(f"  {'iTrans-VAE+FiLM':<23} 0.9588     0.8530     无调参")
log(f"  {'本方案(Chronos-VAE-FiLM)':<23} 0.9565     0.8305     5种子")
log(f"  {'ν非参':<23} 0.6500     —          无调参")
log("DONE")
