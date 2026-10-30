# -*- coding: utf-8 -*-
"""深度学习方法统一对比（统计+ML已完成，只跑DL方法）。
统一 W=90, EP=50, gc.collect防OOM。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random,gc
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
W=90;STR=60;EP=50;BS=64
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]
all_X=[];tw=[];all_W=[]
for u in tu:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"];Wm=ud["W"];all_X.append(X);all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: tw.append(X[t-W+1:t+1])
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in tw])
train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()
# 工况数据（FiLM用）- 提前加载，不在循环中调用adapter
train_conds_list=[]
for u_idx,u in enumerate(tu):
    Wm=all_W[u_idx]
    cyc=adapter.load_unit(u)["cyc"]
    wt=window_ends(Wm.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_conds_list.append(torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32))
train_conds=torch.stack(train_conds_list).cuda()
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"wt":wt,"cyc":cyc,"t_s":t_s,"y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(tw)}")

def evaluate(name,scores):
    all_s=[];all_y=[]
    for u in TEST: all_s.extend(scores[u]);all_y.extend(test_data[u]["y"])
    all_s=np.array(all_s);all_y=np.array(all_y)
    all_yl=np.concatenate([test_data[u]["yl"] for u in TEST])
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else 0
    auc_l=sa(all_yl,all_s);auc_f=sa(all_y,all_s)
    healthy=all_s[all_y==False];p95=np.percentile(healthy,95)
    pred=all_s>p95
    TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/(TP+FP+FN+TN)
    ne=sum(1 for u in TEST for i,s in enumerate(scores[u]) if s>p95 and test_data[u]["y"][i]==False)
    r={"auc_late":auc_l,"auc_full":auc_f,"f1":f1,"prec":prec,"rec":rec,"fpr":fpr,"fnr":fnr,"acc":acc}
    log(f"  {name:<20} AUC={auc_l:.4f} F1={f1:.4f} 漏报={fnr:.4f} 误报={fpr:.4f} 准确率={acc:.4f}")
    with open(f"{RES}/unified_{name}.json","w") as f: json.dump(r,f,indent=2,default=str)
    return r

def get_scores(model,use_film=False):
    model.eval();scores={}
    for u in TEST:
        wt=torch.tensor(test_data[u]["windows"],dtype=torch.float32).cuda()
        with torch.no_grad():
            out=model(wt);xh=out[0] if isinstance(out,tuple) else out
            sq=(wt-xh)**2;scores[u]=sq.mean(2).max(1).values.cpu().numpy()
    return scores

def train_model(model,lr=1e-3,wd=0.01,beta=0.001,use_film=False):
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    o=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    for ep in range(EP):
        p=torch.randperm(len(train_t));model.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS];b=train_t[idx]
            if use_film:
                bw=train_conds[idx]
                out=model(b,bw)
            else:
                out=model(b)
            if isinstance(out,tuple) and len(out)==3:
                xh,mu,lv=out;r=nn.functional.mse_loss(xh,b,reduction='none').sum((1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean();loss=r+beta*kl
            else:
                xh=out[0] if isinstance(out,tuple) else out
                loss=nn.functional.mse_loss(xh,b)
            o.zero_grad();loss.backward();o.step()
        sch.step()
    return model

# LSTM-AE
log("\n--- LSTM-AE ---")
class LSTMAE(nn.Module):
    def __init__(s,nc,hd=128):super().__init__();s.enc=nn.LSTM(nc,hd,batch_first=True);s.to_z=nn.Linear(hd,64);s.from_z=nn.Linear(64,hd);s.dec=nn.LSTM(hd,hd,batch_first=True);s.out=nn.Linear(hd,nc)
    def forward(s,x):h,_=s.enc(x);h=h[:,-1:];z=s.to_z(h);h2=s.from_z(z).repeat(1,x.shape[1],1);out,_=s.dec(h2);return s.out(out),z
m=LSTMAE(N_CH,128).cuda();m=train_model(m,lr=1e-3,wd=0.01)
evaluate("lstm_ae",get_scores(m));del m;gc.collect();torch.cuda.empty_cache()

# LSTM-VAE
log("--- LSTM-VAE ---")
class LSTMVAE(nn.Module):
    def __init__(s,nc,hd=128):super().__init__();s.enc=nn.LSTM(nc,hd,batch_first=True);s.mu=nn.Linear(hd,64);s.lv=nn.Linear(hd,64);s.fl=nn.Linear(64,hd);s.dec=nn.LSTM(hd,hd,batch_first=True);s.out=nn.Linear(hd,nc)
    def forward(s,x):h,_=s.enc(x);h=h[:,-1:];mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv);h2=s.fl(z).repeat(1,x.shape[1],1);out,_=s.dec(h2);return s.out(out),mu,lv
m=LSTMVAE(N_CH,128).cuda();m=train_model(m,lr=1e-4,wd=0.01,beta=0.01)
evaluate("lstm_vae",get_scores(m));del m;gc.collect();torch.cuda.empty_cache()

# CNN-AE
log("--- CNN-AE ---")
class CNNAE(nn.Module):
    def __init__(s,nc,win):super().__init__();s.enc=nn.Sequential(nn.Conv1d(nc,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,16,3,stride=2,padding=1),nn.ReLU());s.to_z=nn.Linear(16*(win//2),32);s.from_z=nn.Linear(32,16*(win//2));s.dec=nn.Sequential(nn.ConvTranspose1d(16,32,3,stride=2,padding=1,output_padding=1),nn.ReLU(),nn.Conv1d(32,nc,3,padding=1));s.wh=win//2
    def forward(s,x):
        B=x.shape[0]
        h=s.enc(x.transpose(1,2)).flatten(1)
        z=s.to_z(h)
        h2=s.from_z(z).reshape(B,16,s.wh)
        return s.dec(h2).transpose(1,2),z
m=CNNAE(N_CH,W).cuda();m=train_model(m,lr=1e-3,wd=0.01)
evaluate("cnn_ae",get_scores(m));del m;gc.collect();torch.cuda.empty_cache()

# MLP-AE
log("--- MLP-AE ---")
class MLPAE(nn.Module):
    def __init__(s,nc,win):super().__init__();fd=nc*win;s.enc=nn.Sequential(nn.Linear(fd,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,64));s.dec=nn.Sequential(nn.Linear(64,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,fd));s.nc=nc;s.win=win
    def forward(s,x):B=x.shape[0];f=x.reshape(B,-1);z=s.enc(f);return s.dec(z).reshape(B,s.win,s.nc),z
m=MLPAE(N_CH,W).cuda();m=train_model(m,lr=1e-3,wd=0.01)
evaluate("mlp_ae",get_scores(m));del m;gc.collect();torch.cuda.empty_cache()

# 本方案 iTrans-VAE+FiLM
log("--- 本方案 ---")
class iTransVAE(nn.Module):
    def __init__(s,nc,win,dm=128):super().__init__();s.nc=nc;s.dm=dm;s.ve=nn.Linear(win,dm);s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02);el=nn.TransformerEncoderLayer(dm,4,256,0.1,batch_first=True);s.enc=nn.TransformerEncoder(el,3);ed=nc*dm;s.mu=nn.Linear(ed,64);s.lv=nn.Linear(ed,64);s.fi=nn.Linear(4,128);s.fl=nn.Linear(64,ed);s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        B=x.shape[0];h=s.ve(x)+s.pe;h=s.enc(h).reshape(B,-1)
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if c is not None:
            g,b=s.fi(c).chunk(2,-1);z=z*(1+g)+b
        h2=s.fl(z).reshape(B,s.nc,s.dm);return s.rc(h2),mu,lv
m=iTransVAE(N_CH,W).cuda();m=train_model(m,lr=1e-3,wd=0.1,beta=0.001,use_film=True)
evaluate("ours",get_scores(m,use_film=True));del m;gc.collect();torch.cuda.empty_cache()

# 汇总
log(f"\n=== 深度学习方法统一对比 ===")
log(f"{'方法':<20} {'AUC':<10} {'F1':<8} {'漏报率':<8} {'误报率':<8} {'准确率':<8}")
log("-"*50)
for name in ["lstm_ae","lstm_vae","cnn_ae","mlp_ae","ours"]:
    try:
        with open(f"{RES}/unified_{name}.json") as f: r=json.load(f)
        log(f"  {name:<18} {r['auc_late']:<10.4f} {r['f1']:<8.4f} {r['fnr']:<8.4f} {r['fpr']:<8.4f} {r['acc']:<8.4f}")
    except: log(f"  {name}: 结果缺失")
log("DONE")
