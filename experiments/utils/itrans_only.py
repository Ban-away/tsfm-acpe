# -*- coding: utf-8 -*-
"""只跑 iTrans-VAE+FiLM（本方案）。"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random,gc
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/code/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
W=90;STR=60;EP=50;BS=64
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/code/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]
all_X=[];tw=[];all_W=[]
for u in tu:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"];Wm=ud["W"];all_X.append(X);all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: tw.append(X[t-W+1:t+1])
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in tw])  # (N, W, nc)
train_t=torch.tensor(train_norm,dtype=torch.float32).cuda()
# 转置为 (N, nc, W) — iTrans 需要变量当token
train_t_itrans=train_t.transpose(1,2)  # (N, nc, W)
# 工况
train_conds_list=[]
for u_idx,u in enumerate(tu):
    Wm=all_W[u_idx];cyc=adapter.load_unit(u)["cyc"]
    wt2=window_ends(Wm.shape[0],W,1,STR)
    for t in wt2:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_conds_list.append(torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32))
train_conds=torch.stack(train_conds_list).cuda()
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])  # (M, W, nc)
    windows_itrans=np.array([w.T for w in windows])  # (M, nc, W) — 转置
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"windows_itrans":windows_itrans,"wt":wt,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(tw)}")

class iTransVAE(nn.Module):
    def __init__(s,nc,win,dm=128):
        super().__init__();s.nc=nc;s.dm=dm
        s.ve=nn.Linear(win,dm)  # win→dm（每个变量的时间序列→token）
        s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,4,256,0.1,batch_first=True)
        s.enc=nn.TransformerEncoder(el,3);ed=nc*dm
        s.mu=nn.Linear(ed,64);s.lv=nn.Linear(ed,64)
        s.fi=nn.Linear(4,128);s.fl=nn.Linear(64,ed);s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        # x: (B, nc, win) — 变量当token
        B=x.shape[0]
        h=s.ve(x)+s.pe  # (B, nc, dm)
        h=s.enc(h).reshape(B,-1)  # (B, nc*dm)
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if c is not None:
            g,b=s.fi(c).chunk(2,-1);z=z*(1+g)+b
        h2=s.fl(z).reshape(B,s.nc,s.dm)  # (B, nc, dm)
        out=s.rc(h2)  # (B, nc, win)
        return out,mu,lv

torch.manual_seed(42);np.random.seed(42);random.seed(42)
m=iTransVAE(N_CH,W).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
log("训练 iTrans-VAE+FiLM...")
for ep in range(EP):
    p=torch.randperm(len(train_t_itrans));m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]
        b=train_t_itrans[idx]  # (B, nc, W)
        bw=train_conds[idx]
        xh,mu,lv=m(b,bw)
        r=nn.functional.mse_loss(xh,b,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
        loss=r+0.001*kl;o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
    sch.step()
    if(ep+1)%25==0:log(f"  Ep {ep+1}: {loss.item():.4f}")

# 评测
m.eval()
all_s=[];all_y=[]
scores={}
for u in TEST:
    wt=torch.tensor(test_data[u]["windows_itrans"],dtype=torch.float32).cuda()  # (M, nc, W)
    with torch.no_grad():
        xh,_,_=m(wt)
        # xh 和 wt 都是 (M, nc, W)，计算MSE
        sq=(wt-xh)**2
        # 逐通道max：先在时间维度(W)取mean，再在通道维度(nc)取max
        scores[u]=sq.mean(dim=2).max(dim=1).values.cpu().numpy()
    all_s.extend(scores[u]);all_y.extend(test_data[u]["y"])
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
log(f"\n=== 本方案(iTrans-VAE+FiLM) ===")
log(f"  AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f}")
log(f"  F1={f1:.4f} 精确率={prec:.4f} 召回率={rec:.4f}")
log(f"  误报率={fpr:.4f} 漏报率={fnr:.4f} 准确率={acc:.4f}")
r={"auc_late":auc_l,"auc_full":auc_f,"f1":f1,"prec":prec,"rec":rec,"fpr":fpr,"fnr":fnr,"acc":acc}
with open(f"{RES}/unified_ours.json","w") as f: json.dump(r,f,indent=2,default=str)
log("DONE")
