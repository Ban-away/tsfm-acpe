# -*- coding: utf-8 -*-
"""PHM2024新配置补跑（W=60/EP=300），统一配置最后一个缺口。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

W=60; STR=60; EP=300; LR=0.002; DR=0.2; WD=0.001; BETA=0.001; BS=64

class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, dr=0.2):
        super().__init__(); self.n_ch=n_ch; self.dm=dm
        self.ve=nn.Linear(win,dm); self.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        self.enc=nn.TransformerEncoder(el,nl); ed=n_ch*dm
        self.mu=nn.Linear(ed,la); self.lv=nn.Linear(ed,la)
        self.fl=nn.Linear(la,ed); self.rc=nn.Linear(dm,win)
    def forward(self,x):
        B=x.shape[0]; h=self.ve(x)+self.pe; h=self.enc(h).reshape(B,-1)
        mu=self.mu(h); lv=self.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h2=self.fl(z).reshape(B,self.n_ch,self.dm); return self.rc(h2),mu,lv

# 加载PHM2024
phm_dir = "/root/autodl-tmp/data/PHM"
X_df = pd.read_csv(os.path.join(phm_dir, "X_train.csv"))
y_df = pd.read_csv(os.path.join(phm_dir, "y_train.csv"))
sensors = ["trq_measured","oat","mgt","pa","ias","np","ng"]
df = X_df.merge(y_df[["id","faulty"]], on="id")
normal = df[df["faulty"]==0][sensors].to_numpy(np.float32)
abnormal = df[df["faulty"]==1][sensors].to_numpy(np.float32)
mu = normal.mean(0); sigma = normal.std(0)+1e-6
n_ch = len(sensors)
log(f"PHM2024: normal={len(normal)} abnormal={len(abnormal)} sensors={n_ch}")

# 训练窗
norm_tensors = []
wt = window_ends(normal.shape[0], W, 1, STR)
for t in wt:
    xn = (normal[t-W+1:t+1]-mu)/sigma
    norm_tensors.append(torch.tensor(xn.T, dtype=torch.float32))
log(f"训练窗:{len(norm_tensors)}")

# 训练
torch.manual_seed(42); np.random.seed(42); random.seed(42)
model = iTransVAEFiLM(n_ch, W, 128, 4, 3, 64, DR).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
tx = torch.stack(norm_tensors).cuda()
for ep in range(EP):
    perm = np.random.permutation(len(norm_tensors)); model.train()
    for bi in range(0, len(perm), BS):
        idx=perm[bi:bi+BS]; bx=tx[idx]
        xh,mu_v,lv=model(bx)
        r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu_v**2-lv.exp()).sum(1).mean()
        loss=r+BETA*kl; opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    sch.step()
    if (ep+1)%100==0: log(f"  Ep {ep+1}: loss={loss.item():.4f}")

# 阈值
model.eval(); train_err=[]
with torch.no_grad():
    for bi in range(0,len(tx),BS):
        bx=tx[bi:bi+BS]
        xh,_,_=model(bx); sq=(bx-xh)**2
        train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
thr=np.percentile(np.array(train_err),95)

# 评测
def get_scores(data):
    wt2=window_ends(data.shape[0],W,1,STR); sc=[]
    for bi in range(0,len(wt2),BS):
        wb=wt2[bi:bi+BS]
        bx=torch.stack([torch.tensor(((data[t-W+1:t+1]-mu)/sigma).T,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=model(bx); sq=(bx-xh)**2
            sc.extend(sq.mean(2).max(1).values.cpu().numpy())
    return np.array(sc[:len(wt2)])

normal_s=get_scores(normal); abnormal_s=get_scores(abnormal)
all_s=np.concatenate([normal_s,abnormal_s])
all_y=np.concatenate([np.zeros(len(normal_s),dtype=bool),np.ones(len(abnormal_s),dtype=bool)])
auc=roc_auc_score(all_y,all_s)
pred=all_s>thr
TP=int(np.sum(pred&all_y)); FP=int(np.sum(pred&~all_y))
FN=int(np.sum(~pred&all_y)); TN=int(np.sum(~pred&~all_y))
tot=TP+FP+FN+TN
prec=TP/(TP+FP) if TP+FP>0 else 0; rec=TP/(TP+FN) if TP+FN>0 else 0
f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
fpr=FP/(FP+TN) if FP+TN>0 else 0; fnr=FN/(FN+TP) if FN+TP>0 else 0
acc=(TP+TN)/tot if tot>0 else 0

r={"auc_late":float(auc),"auc_full":float(auc),"f1":float(f1),"prec":float(prec),
   "rec":float(rec),"fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),
   "n_early":0,"n_units":0,"note":"点异常，无检测延迟"}
log(f"\n=== PHM2024新配置(W60/EP300) ===")
log(f"  AUC={auc:.4f} F1={f1:.4f} 精确率={prec:.4f} 召回率={rec:.4f}")
log(f"  误报率={fpr:.4f} 漏报率={fnr:.4f} 准确率={acc:.4f}")
with open(f"{RES}/phm2024_new_config.json","w") as f:
    json.dump(r,f,indent=2,default=str)
log("DONE")
