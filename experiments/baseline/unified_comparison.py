# -*- coding: utf-8 -*-
"""统一公平对比：所有方法在 W=90, EP=50 下，各自最优超参，统一完整指标。

统一前提：
- W=90, STR=60, EP=50
- 数据划分: train[2,5,10,16,18], test[11,14,15,20]
- 归一化: 训练集健康段统计
- 评测: AUC + P/R/F1/FPR/FNR + 检测延迟(P95,k=3)

每个方法用各自多轮调优后的最优内部超参。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

# === 统一配置 ===
W=90;STR=60;EP=50;BS=64
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

# === 统一数据加载 ===
all_X=[];train_windows=[]
for u in tu:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"];all_X.append(X)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: train_windows.append(X[t-W+1:t+1])
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in train_windows])  # (N, W, N_CH)
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"wt":wt,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"统一配置: W={W}, STR={STR}, EP={EP}, 训练窗={len(train_windows)}")

# === 统一评测函数 ===
def evaluate(name, scores_per_unit):
    """统一评测: AUC + P/R/F1/FPR/FNR + 检测延迟"""
    all_s=[];all_y=[];all_yl=[]
    for u in TEST:
        all_s.extend(scores_per_unit[u]);all_y.extend(test_data[u]["y"]);all_yl.extend(test_data[u]["yl"])
    all_s=np.array(all_s);all_y=np.array(all_y);all_yl=np.array(all_yl)
    
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    auc_full=sa(all_y,all_s);auc_late=sa(all_yl,all_s)
    
    healthy=all_s[all_y==False]
    # P95阈值下的完整指标
    p95=np.percentile(healthy,95)
    pred=all_s>p95
    TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/(TP+FP+FN+TN)
    
    # 检测延迟(P95, k=3)
    n_early=0;delays=[]
    for u in TEST:
        s=scores_per_unit[u];cyc=test_data[u]["cyc"];t_s=test_data[u]["t_s"];wt=test_data[u]["wt"]
        consec=0;alarm=-1
        for i,e in enumerate(s):
            if e>p95:consec+=1
            else:consec=0
            if consec>=3 and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
            d=int(wt_cyc[alarm]-t_s_cyc) if t_s_cyc>0 else None
            if d is not None and d<0:n_early+=1
            delays.append(d)
        else:delays.append(None)
    
    result={"auc_full":auc_full,"auc_late":auc_late,"f1":f1,"prec":prec,"rec":rec,
            "fpr":fpr,"fnr":fnr,"acc":acc,"n_early":n_early,"delays":delays}
    log(f"  {name:<20} AUC={auc_late:.4f} F1={f1:.4f} 漏报={fnr:.4f} 误报={fpr:.4f} 准确率={acc:.4f} 提前={n_early}/4")
    with open(f"{RES}/unified_{name}.json","w") as f: json.dump(result,f,indent=2,default=str)
    return result

# === 窗口统计特征 ===
def window_features(windows, types=["mean","std","slope","max","min","range"]):
    N=len(windows);feats=[]
    if "mean" in types:feats.append(windows.mean(axis=1))
    if "std" in types:feats.append(windows.std(axis=1))
    if "slope" in types:
        x=np.arange(W);feats.append(np.array([np.polyfit(x,windows[i],1)[0] for i in range(N)]))
    if "max" in types:feats.append(windows.max(axis=1))
    if "min" in types:feats.append(windows.min(axis=1))
    if "range" in types:feats.append(windows.max(axis=1)-windows.min(axis=1))
    return np.concatenate(feats,axis=1)

# ============================================================
all_results={}

# === 1. z-score ===
log("\n--- z-score ---")
train_means=train_norm.mean(axis=1)
h_mean=train_means.mean(0);h_std=train_means.std(0)+1e-8
scores={}
for u in TEST:
    wm=test_data[u]["windows"].mean(axis=1)
    scores[u]=np.abs((wm-h_mean)/h_std).max(axis=1)
all_results["zscore"]=evaluate("zscore",scores)

# === 2. IQR ===
log("--- IQR ---")
q1=np.percentile(train_means,25,0);q3=np.percentile(train_means,75,0)
iqr=q3-q1+1e-8;med=np.median(train_means,0)
scores={}
for u in TEST:
    wm=test_data[u]["windows"].mean(axis=1)
    scores[u]=(np.abs(wm-med)/iqr).max(axis=1)
all_results["iqr"]=evaluate("iqr",scores)

# === 3. SVM ===
log("--- SVM ---")
train_feat=window_features(train_norm)
pca=PCA(n_components=30);train_feat_pca=pca.fit_transform(train_feat)
svm=OneClassSVM(kernel='linear',nu=0.05,gamma='scale');svm.fit(train_feat_pca)
scores={}
for u in TEST:
    feat=window_features(test_data[u]["windows"])
    scores[u]=-svm.decision_function(pca.transform(feat))
all_results["svm"]=evaluate("svm",scores)

# === 4. IF ===
log("--- IF ---")
train_flat=train_norm.reshape(len(train_norm),-1)
iforest=IsolationForest(n_estimators=500,contamination=0.01,random_state=42)
iforest.fit(train_flat)
scores={}
for u in TEST:
    w=test_data[u]["windows"].reshape(len(test_data[u]["windows"]),-1)
    scores[u]=-iforest.score_samples(w)
all_results["isoforest"]=evaluate("isoforest",scores)

# === 深度学习方法 ===
train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()

class LSTMAE(nn.Module):
    def __init__(s,nc,hd=256,la=64):
        super().__init__();s.enc=nn.LSTM(nc,hd,batch_first=True)
        s.to_z=nn.Linear(hd,la);s.from_z=nn.Linear(la,hd)
        s.dec=nn.LSTM(hd,hd,batch_first=True);s.out=nn.Linear(hd,nc)
    def forward(s,x):
        h,_=s.enc(x);h=h[:,-1:];z=s.to_z(h)
        h2=s.from_z(z).repeat(1,x.shape[1],1);out,_=s.dec(h2)
        return s.out(out),z

class LSTMVAE(nn.Module):
    def __init__(s,nc,hd=128,la=64):
        super().__init__();s.enc=nn.LSTM(nc,hd,batch_first=True)
        s.mu=nn.Linear(hd,la);s.lv=nn.Linear(hd,la);s.fl=nn.Linear(la,hd)
        s.dec=nn.LSTM(hd,hd,batch_first=True);s.out=nn.Linear(hd,nc)
    def forward(s,x):
        h,_=s.enc(x);h=h[:,-1:]
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h2=s.fl(z).repeat(1,x.shape[1],1);out,_=s.dec(h2)
        return s.out(out),mu,lv

class CNNAE(nn.Module):
    def __init__(s,nc,win,la=32):
        super().__init__();s.enc=nn.Sequential(nn.Conv1d(nc,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,16,3,stride=2,padding=1),nn.ReLU())
        s.to_z=nn.Linear(16*(win//2),la);s.from_z=nn.Linear(la,16*(win//2))
        s.dec=nn.Sequential(nn.ConvTranspose1d(16,32,3,stride=2,padding=1,output_padding=1),nn.ReLU(),nn.Conv1d(32,nc,3,padding=1))
        s.wh=win//2
    def forward(s,x):
        B=x.shape[0];h=s.enc(x).flatten(1);z=s.to_z(h)
        h2=s.from_z(z).reshape(B,16,s.wh);return s.dec(h2),z

class MLPAE(nn.Module):
    def __init__(s,nc,win,la=64):
        super().__init__();fd=nc*win
        s.enc=nn.Sequential(nn.Linear(fd,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,la))
        s.dec=nn.Sequential(nn.Linear(la,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,fd))
        s.nc=nc;s.win=win
    def forward(s,x):
        B=x.shape[0];f=x.reshape(B,-1);z=s.enc(f)
        return s.dec(z).reshape(B,s.nc,s.win),z

class iTransVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=4):
        super().__init__();s.nc=nc;s.dm=dm;s.uf=uf
        s.ve=nn.Linear(win,dm);s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl);ed=nc*dm
        s.mu=nn.Linear(ed,la);s.lv=nn.Linear(ed,la)
        if uf:s.fi=nn.Linear(cd,la*2)
        s.fl=nn.Linear(la,ed);s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        B=x.shape[0];h=s.ve(x)+s.pe;h=s.enc(h).reshape(B,-1)
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if s.uf and c is not None:g,b=s.fi(c).chunk(2,-1);z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

def train_dl(model, name, lr=1e-3, wd=0.01, use_film=False, beta=0.001):
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    o=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    for ep in range(EP):
        p=torch.randperm(len(train_t));model.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS];b=train_t[idx]
            if use_film:
                # 需要工况输入
                all_W=[]
                for u in tu:
                    ud=adapter.load_unit(u);Wm=ud["W"];cyc=ud["cyc"]
                    wt=window_ends(Wm.shape[0],W,1,STR)
                    for t in wt:
                        if t+1<len(cyc) and cyc[t+1]<3:all_W.append(Wm[t-W+1:t+1].mean(0))
                aw=np.array(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
                bw=torch.stack([torch.tensor((aw[i]-mw)/sw,dtype=torch.float32) for i in idx]).cuda()
                out=model(b,bw)
            else:
                out=model(b)
            if isinstance(out,tuple) and len(out)==3:
                xh,mu,lv=out;r=nn.functional.mse_loss(xh,b,reduction='none').sum((1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean();loss=r+beta*kl
            elif isinstance(out,tuple):
                xh=out[0];loss=nn.functional.mse_loss(xh,b)
            else:
                loss=nn.functional.mse_loss(out,b)
            o.zero_grad();loss.backward();o.step()
        sch.step()
    model.eval()
    scores={}
    for u in TEST:
        w=test_data[u]["windows"];wt=torch.tensor(w,dtype=torch.float32).cuda()
        with torch.no_grad():
            out=model(wt);xh=out[0] if isinstance(out,tuple) else out;sq=(wt-xh)**2
            scores[u]=sq.mean(2).max(1).values.cpu().numpy()
    del model;torch.cuda.empty_cache()
    return scores

# === 5. LSTM-AE ===
log("--- LSTM-AE ---")
m=LSTMAE(N_CH,hd=256).cuda()
scores=train_dl(m,"lstm_ae",lr=1e-3,wd=0.01)
all_results["lstm_ae"]=evaluate("lstm_ae",scores)

# === 6. LSTM-VAE ===
log("--- LSTM-VAE ---")
m=LSTMVAE(N_CH,hd=128).cuda()
scores=train_dl(m,"lstm_vae",lr=1e-4,wd=0.01,beta=0.01)
all_results["lstm_vae"]=evaluate("lstm_vae",scores)

# === 7. CNN-AE ===
log("--- CNN-AE ---")
m=CNNAE(N_CH,W).cuda()
scores=train_dl(m,"cnn_ae",lr=1e-3,wd=0.01)
all_results["cnn_ae"]=evaluate("cnn_ae",scores)

# === 8. MLP-AE ===
log("--- MLP-AE ---")
m=MLPAE(N_CH,W).cuda()
scores=train_dl(m,"mlp_ae",lr=1e-3,wd=0.01)
all_results["mlp_ae"]=evaluate("mlp_ae",scores)

# === 9. 本方案 iTrans-VAE+FiLM ===
log("--- 本方案(iTrans-VAE+FiLM) ---")
m=iTransVAE(N_CH,W,dr=0.1,uf=True,cd=4).cuda()
scores=train_dl(m,"itrans_vae_film",lr=1e-3,wd=0.1,use_film=True,beta=0.001)
all_results["ours"]=evaluate("ours",scores)

# === 汇总 ===
log(f"\n{'='*80}")
log(f"=== 统一公平对比（W=90, EP=50, 各自最优超参, P95阈值）===")
log(f"{'='*80}")
log(f"{'方法':<20} {'AUC_late':<10} {'F1':<8} {'精确率':<8} {'召回率':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前/4':<8}")
log("-"*86)
for name in ["zscore","iqr","isoforest","svm","lstm_vae","lstm_ae","cnn_ae","mlp_ae","ours"]:
    r=all_results[name]
    log(f"  {name:<18} {r['auc_late']:<10.4f} {r['f1']:<8.4f} {r['prec']:<8.4f} {r['rec']:<8.4f} {r['fpr']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f} {r['n_early']}/4")

log(f"\n本方案 vs 各基线（完整指标差距）:")
ours=all_results["ours"]
for name in ["zscore","iqr","isoforest","svm","lstm_vae","lstm_ae","cnn_ae","mlp_ae"]:
    r=all_results[name]
    log(f"  vs {name:<18}: AUC={ours['auc_late']-r['auc_late']:+.4f} F1={ours['f1']-r['f1']:+.4f} 漏报={ours['fnr']-r['fnr']:+.4f}")

with open(f"{RES}/unified_comparison.json","w") as f: json.dump(all_results,f,indent=2,default=str)
log("DONE")
