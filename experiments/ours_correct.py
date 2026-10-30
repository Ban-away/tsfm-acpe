# -*- coding: utf-8 -*-
"""iTrans-VAE+FiLM 完整指标（复用supplement_validation.py正确代码）。"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
W=90;STR=60;EP=50;BS=64;BE=0.001
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

# 配对生成训练数据（关键！同一循环生成传感器+工况）
train_data=[]
for u in tu:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_data.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(axis=0)))
all_X=np.concatenate([adapter.load_unit(u)["X"] for u in tu],axis=0)
mu_x=all_X.mean(axis=0);sigma_x=all_X.std(axis=0)+1e-6
all_W=np.concatenate([adapter.load_unit(u)["W"] for u in tu],axis=0)
mu_w=all_W.mean(axis=0);sigma_w=all_W.std(axis=0)+1e-6
train_tensors=[]
for x_w,w_w in train_data:
    xn=(x_w-mu_x)/sigma_x;wn=(w_w-mu_w)/sigma_w
    train_tensors.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
log(f"训练窗:{len(train_tensors)}")

class iTransVAEFiLM(nn.Module):
    def __init__(self,n_ch,win,dm=128,nh=4,nl=3,la=64,cd=4,dr=0.1):
        super().__init__();self.n_ch=n_ch;self.dm=dm
        self.ve=nn.Linear(win,dm);self.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        self.enc=nn.TransformerEncoder(el,nl);ed=n_ch*dm
        self.mu=nn.Linear(ed,la);self.lv=nn.Linear(ed,la)
        self.film=nn.Linear(cd,la*2);self.fl=nn.Linear(la,ed);self.rc=nn.Linear(dm,win)
    def forward(self,x,cond):
        B=x.shape[0];h=self.ve(x)+self.pe;h=self.enc(h).reshape(B,-1)
        mu=self.mu(h);lv=self.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=self.film(cond).chunk(2,-1);z=z*(1+g)+b
        h2=self.fl(z).reshape(B,self.n_ch,self.dm);return self.rc(h2),mu,lv

torch.manual_seed(42);np.random.seed(42);random.seed(42)
m=iTransVAEFiLM(N_CH,W,128,4,3,64,N_W,0.1).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
log("训练...")
for ep in range(EP):
    perm=np.random.permutation(len(train_tensors));m.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS]
        bx=torch.stack([train_tensors[i][0] for i in idx]).cuda()
        bw=torch.stack([train_tensors[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw)
        r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
        loss=r+BE*kl;o.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
    sch.step()
    if(ep+1)%25==0:log(f"  Ep {ep+1}: {loss.item():.4f}")

# 评测：完整指标
m.eval()
all_s=[];all_y=[];all_yl=[]
scores={}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=window_ends(X.shape[0],W,1,STR)
    am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        bx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T,dtype=torch.float32) for t in wb]).cuda()
        bw=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=m(bx,bw);sq=(bx-xh)**2
            am.extend(sq.mean(2).max(1).values.cpu().numpy())
    am=np.nan_to_num(np.array(am[:len(wt)]))
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    y=(wt+1)>=t_s;yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
    all_s.extend(am);all_y.extend(y);all_yl.extend(yl)
    scores[u]={"errors":am,"y":y,"yl":yl,"wt":wt,"cyc":cyc,"t_s":t_s}
all_s=np.array(all_s);all_y=np.array(all_y);all_yl=np.array(all_yl)

auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
healthy=all_s[all_y==False];p95=np.percentile(healthy,95)
pred=all_s>p95
TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
acc=(TP+TN)/(TP+FP+FN+TN)

# 检测延迟(P95,k=3)
n_early=0;delays=[]
for u in TEST:
    s=scores[u]["errors"];cyc=scores[u]["cyc"];t_s=scores[u]["t_s"];wt=scores[u]["wt"]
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

log(f"\n=== 本方案(iTrans-VAE+FiLM) 完整指标 ===")
log(f"  AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f}")
log(f"  F1={f1:.4f} 精确率={prec:.4f} 召回率={rec:.4f}")
log(f"  误报率={fpr:.4f} 漏报率={fnr:.4f} 准确率={acc:.4f}")
log(f"  检测延迟: {n_early}/4提前")
for u in TEST:
    d=delays[TEST.index(u)]
    log(f"    u{u}: {'提前'+str(-d) if d and d<0 else '延迟'+str(d) if d else '未告警'}")

r={"auc_late":auc_l,"auc_full":auc_f,"f1":f1,"prec":prec,"rec":rec,"fpr":fpr,"fnr":fnr,"acc":acc,"n_early":n_early}
with open(f"{RES}/unified_ours.json","w") as f: json.dump(r,f,indent=2,default=str)
log("DONE")
