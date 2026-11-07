# -*- coding: utf-8 -*-
"""传统方法正式对比：z-score/IQR/OCSVM/IsolationForest/LSTM-AE/LSTM-VAE。

统一 DS02 数据，50ep（深度学习），统一评测 late_max/full_max。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/code/src")
def log(m): print(m,flush=True)
W=90;STR=60;EP=50;BS=64;LA=64;BE=0.001
RES="/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/code/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
all_X=[]; train_windows=[]; 
for u in tu:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]; all_X.append(X)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: train_windows.append(X[t-W+1:t+1])
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
# 归一化训练窗
train_norm=np.array([(w-mx)/sx for w in train_windows])  # (N, 90, 14)
# 测试数据
test_data={}
for u in TEST:
    ud=adapter.load_unit(u); X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
    y=(wt+1)>=t_s; yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
    test_data[u]={"windows":windows,"wt":wt,"y":y,"yl":yl}
log(f"训练窗: {len(train_windows)}, 通道: {N_CH}")

def eval_scores(name, scores_dict):
    """统一评测"""
    ll=[]; fl=[]; res={}
    for u in TEST:
        s=scores_dict[u]; y=test_data[u]["y"]; yl=test_data[u]["yl"]
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,s),"full_max":sa(y,s)}; res[str(u)]=r
        if not np.isnan(r["late_max"]): ll.append(r["late_max"])
        if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    summary={"late_max":np.mean(ll),"full_max":np.mean(fl)}
    log(f"  {name}: late={summary['late_max']:.4f} full={summary['full_max']:.4f}")
    with open(f"{RES}/baseline_{name}.json","w") as f:
        json.dump({"results":res,"summary":summary},f,indent=2,default=str)
    return summary

# === 1. z-score ===
log("\n=== z-score ===")
train_flat=train_norm.reshape(len(train_norm),-1)  # (N, 90*14)
ch_mean=train_flat.mean(0); ch_std=train_flat.std(0)+1e-8
z_scores={}
for u in TEST:
    w=test_data[u]["windows"]  # (M, 90, 14)
    wf=w.reshape(len(w),-1)
    z=np.abs((wf-ch_mean)/ch_std)
    # 逐通道max的均值（每窗口）
    z_reshaped=z.reshape(len(w),W,N_CH)
    scores=z_reshaped.mean(axis=1).max(axis=1)  # (M,)
    z_scores[u]=scores
eval_scores("zscore",z_scores)

# === 2. IQR ===
log("\n=== IQR ===")
q1=np.percentile(train_flat,25,axis=0); q3=np.percentile(train_flat,75,axis=0)
iqr=q3-q1+1e-8; median=np.median(train_flat,axis=0)
iqr_scores={}
for u in TEST:
    w=test_data[u]["windows"]; wf=w.reshape(len(w),-1)
    dev=np.abs(wf-median)/iqr
    dev_r=dev.reshape(len(w),W,N_CH)
    scores=dev_r.mean(1).max(1)
    iqr_scores[u]=scores
eval_scores("iqr",iqr_scores)

# === 3. One-Class SVM ===
log("\n=== One-Class SVM ===")
# 降维（SVM对高维慢）
from sklearn.decomposition import PCA
pca=PCA(n_components=20)
train_pca=pca.fit_transform(train_flat)
ocsvm=OneClassSVM(kernel='rbf',nu=0.05,gamma='scale')
ocsvm.fit(train_pca)
svm_scores={}
for u in TEST:
    w=test_data[u]["windows"]; wf=w.reshape(len(w),-1)
    wf_pca=pca.transform(wf)
    scores=-ocsvm.decision_function(wf_pca)  # 负=异常
    svm_scores[u]=scores
eval_scores("ocsvm",svm_scores)

# === 4. Isolation Forest ===
log("\n=== Isolation Forest ===")
iforest=IsolationForest(n_estimators=100,contamination=0.05,random_state=42)
iforest.fit(train_flat)
if_scores={}
for u in TEST:
    w=test_data[u]["windows"]; wf=w.reshape(len(w),-1)
    scores=-iforest.score_samples(wf)  # 负=异常
    if_scores[u]=scores
eval_scores("isoforest",if_scores)

# === 5. LSTM-AE ===
log("\n=== LSTM-AE ===")
class LSTMAE(nn.Module):
    def __init__(s,nc,win,la=64):
        super().__init__(); s.nc=nc; s.la=la
        s.enc=nn.LSTM(nc,64,batch_first=True)
        s.to_latent=nn.Linear(64,la)
        s.from_latent=nn.Linear(la,64)
        s.dec=nn.LSTM(64,nc,batch_first=True)
    def forward(s,x):
        # x: (B, W, nc)
        B=x.shape[0]
        h,_=s.enc(x); h=h[:,-1,:]  # (B, 64)
        z=s.to_latent(h); h2=s.from_latent(z).unsqueeze(1).repeat(1,x.shape[1],1)
        out,_=s.dec(h2)
        return out,z
torch.manual_seed(42);np.random.seed(42);random.seed(42)
lstm_ae=LSTMAE(N_CH,W,LA).cuda()
o=torch.optim.AdamW(lstm_ae.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()
for ep in range(EP):
    perm=torch.randperm(len(train_t))
    lstm_ae.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; batch=train_t[idx]
        xh,_=lstm_ae(batch)
        loss=nn.functional.mse_loss(xh,batch)
        o.zero_grad();loss.backward();o.step()
    sch.step()
    if(ep+1)%25==0: log(f"    Ep {ep+1}: {loss.item():.4f}")
lstm_ae.eval()
lstm_scores={}
for u in TEST:
    w=test_data[u]["windows"]
    wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_=lstm_ae(wt)
        sq=(wt-xh)**2
        scores=sq.mean(1).max(1).cpu().numpy()  # 逐通道max
    lstm_scores[u]=scores
eval_scores("lstm_ae",lstm_scores)

# === 6. LSTM-VAE ===
log("\n=== LSTM-VAE ===")
class LSTMVAE(nn.Module):
    def __init__(s,nc,win,la=64):
        super().__init__(); s.nc=nc; s.la=la
        s.enc=nn.LSTM(nc,64,batch_first=True)
        s.to_mu=nn.Linear(64,la); s.to_lv=nn.Linear(64,la)
        s.fl=nn.Linear(la,64)
        s.dec=nn.LSTM(64,nc,batch_first=True)
    def forward(s,x):
        h,_=s.enc(x); h=h[:,-1,:]
        mu=s.to_mu(h); lv=s.to_lv(h)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h2=s.fl(z).unsqueeze(1).repeat(1,x.shape[1],1)
        out,_=s.dec(h2)
        return out,mu,lv
torch.manual_seed(42);np.random.seed(42);random.seed(42)
lstm_vae=LSTMVAE(N_CH,W,LA).cuda()
o=torch.optim.AdamW(lstm_vae.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
for ep in range(EP):
    perm=torch.randperm(len(train_t))
    lstm_vae.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]; batch=train_t[idx]
        xh,mu,lv=lstm_vae(batch)
        r=nn.functional.mse_loss(xh,batch,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
        loss=r+BE*kl; o.zero_grad();loss.backward();o.step()
    sch.step()
    if(ep+1)%25==0: log(f"    Ep {ep+1}: {loss.item():.4f}")
lstm_vae.eval()
lstm_vae_scores={}
for u in TEST:
    w=test_data[u]["windows"]; wt=torch.tensor(w,dtype=torch.float32).cuda()
    with torch.no_grad():
        xh,_,_=lstm_vae(wt); sq=(wt-xh)**2
        scores=sq.mean(1).max(1).cpu().numpy()
    lstm_vae_scores[u]=scores
eval_scores("lstm_vae",lstm_vae_scores)

# === 汇总 ===
log(f"\n=== 全部方法对比 ===")
log(f"{'方法':<20} {'late_max':<10} {'full_max':<10}")
log("-"*40)
summaries={}
for name,scores in [("zscore",z_scores),("iqr",iqr_scores),("ocsvm",svm_scores),
                     ("isoforest",if_scores),("lstm_ae",lstm_scores),("lstm_vae",lstm_vae_scores)]:
    ll=[]; fl=[]
    for u in TEST:
        y=test_data[u]["y"]; yl=test_data[u]["yl"]; s=scores[u]
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        if not np.isnan(sa(yl,s)): ll.append(sa(yl,s))
        if not np.isnan(sa(y,s)): fl.append(sa(y,s))
    lm=np.mean(ll); fm=np.mean(fl)
    summaries[name]={"late_max":lm,"full_max":fm}
    log(f"  {name:<18} {lm:<10.4f} {fm:<10.4f}")
# 加入已有结果
log(f"  {'CNN-AE':<18} 0.8817     0.7316")
log(f"  {'MLP-AE':<18} 0.9096     0.7983")
log(f"  {'iTrans-VAE':<18} 0.9176     0.7678")
log(f"  {'iTrans-VAE+FiLM':<18} 0.9588     0.8530")
log(f"  {'Chronos-VAE-FiLM':<18} 0.9565     0.8305")
log(f"  {'ν非参':<18} 0.6500     —")
log("DONE")
