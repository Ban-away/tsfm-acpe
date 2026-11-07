# -*- coding: utf-8 -*-
"""Chronos-2 5种子验证（最优配置cfg4）。

配置: W=60, EP=300, wd=0.001, lr_enc=1e-3, lr_head=2e-3, dropout=0.2
种子: [42, 123, 456, 789, 2024]
数据: N-CMAPSS DS02, train[2,5,10,16,18]健康段, test[11,14,15,20]
阈值: 训练数据P95
指标: AUC(late/full) + F1 + P/R + FPR/FNR + acc + 检测延迟
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
from scipy import stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

W=60; STR=60; EP=300; BS=64; LATENT=64; BETA=0.001; DROP=0.2; WD=0.001
LR_ENC=1e-3; LR_HEAD=2e-3  # cfg4最优
SEEDS=[42, 123, 456, 789, 2024]

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg=load_config(None,{"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/code/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self,x,loc_scale=None):
        s=x.shape
        return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self,ns,dm,win,lat,cond_dim,drop):
        super().__init__()
        enc_dim=ns*dm
        self.to_mu=nn.Linear(enc_dim,lat);self.to_logvar=nn.Linear(enc_dim,lat)
        self.film=nn.Linear(cond_dim,lat*2)
        self.from_latent=nn.Linear(lat,enc_dim);self.recon=nn.Linear(dm,win)
        self.ns=ns;self.dm=dm
    def forward(self,h,cond):
        B=h.shape[0]//self.ns
        pooled=h[:,:-2,:].mean(dim=1).reshape(B,self.ns,self.dm)
        flat=pooled.reshape(B,-1)
        mu=self.to_mu(flat);lv=self.to_logvar(flat)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=self.film(cond).chunk(2,dim=-1);z=z*(1+g)+b
        h_dec=self.from_latent(z).reshape(B,self.ns,self.dm)
        return self.recon(h_dec),mu,lv

# 数据
all_X=[];all_W=[];train_data=[]
for u in tu:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    all_X.append(X);all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_data.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
train_tensors=[]
for xw,ww in train_data:
    xn=(xw-mx)/sx;wn=(ww-mw)/sw
    train_tensors.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
log(f"训练窗:{len(train_tensors)} 配置:W={W}/EP={EP}/lr_enc={LR_ENC}/lr_head={LR_HEAD}/wd={WD}")

N_S=N_CH
def run_one(seed):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod,InstanceNorm):
            parts=nm.split('.');parent=pipe.model
            for p in parts[:-1]:parent=getattr(parent,p)
            setattr(parent,parts[-1],IdentityNorm())
    pipe.model.train()
    ud0=adapter.load_unit(2)
    ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
    gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
    with torch.enable_grad():
        h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S,_,D_M=h0.shape
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,DROP).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},
                           {"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_tensors))
        pipe.model.train();head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS];B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,mu,lv=head(h,conds)
                r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss=r+BETA*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),1.0)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"    s{seed} Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    # 训练阈值
    pipe.model.eval();head.eval();train_err=[]
    with torch.no_grad():
        for bi in range(0,len(train_tensors),32):
            idx=list(range(bi,min(bi+32,len(train_tensors))));B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            train_err.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    # 评测
    all_s=[];all_y=[];all_yl=[];n_early=0
    for u in TEST:
        td=test_data[u];X,Wm,cyc=td["X"],td["Wm"],td["cyc"];wt=td["wt"];t_s=td["t_s"]
        sc=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32];B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_=head(h,conds);sq=(ctxs-xh)**2
                sc.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        sc=np.array(sc[:len(wt)])
        all_s.extend(sc);all_y.extend(td["y"]);all_yl.extend(td["yl"])
        consec=0;alarm=-1
        for i,e in enumerate(sc):
            if e>thr:consec+=1
            else:consec=0
            if consec>=3 and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else t_s
            if int(wt_cyc[alarm]-t_s_cyc)<0:n_early+=1
    all_s=np.asarray(all_s,dtype=np.float64);all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)
    auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    del pipe,head;torch.cuda.empty_cache()
    return {"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
            "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
            "fnr":float(fnr),"acc":float(acc),"n_early":n_early,"seed":seed}

# ============================================================
all_results=[]
for i,seed in enumerate(SEEDS):
    log(f"\n--- Seed {seed} ({i+1}/5) ---")
    r=run_one(seed)
    all_results.append(r)
    log(f"  AUC={r['auc_late']:.4f} F1={r['f1']:.4f} FPR={r['fpr']:.4f} FNR={r['fnr']:.4f} acc={r['acc']:.4f} early={r['n_early']}/4")

# 统计
log(f"\n{'='*70}")
log(f"=== Chronos-2 5种子统计（cfg4最优配置）===")
log(f"{'='*70}")
svm_vals={"auc_late":0.889,"f1":0.765,"fpr":0.300,"fnr":0.302,"acc":0.698}
log(f"{'指标':<12} {'mean':<10} {'std':<10} {'min':<10} {'max':<10} {'SVM':<10} {'p值':<10}")
log("-"*72)
for metric in ["auc_late","f1","fpr","fnr","acc"]:
    vals=[r[metric] for r in all_results]
    mean_v=np.mean(vals);std_v=np.std(vals);min_v=np.min(vals);max_v=np.max(vals)
    svm_v=svm_vals[metric]
    t_stat,p_val=stats.ttest_1samp(vals,svm_v)
    sig="***" if p_val<0.001 else "**" if p_val<0.01 else "*" if p_val<0.05 else "ns"
    log(f"  {metric:<12} {mean_v:<10.4f} {std_v:<10.4f} {min_v:<10.4f} {max_v:<10.4f} {svm_v:<10.4f} {p_val:.4f}{sig}")
early_vals=[r["n_early"] for r in all_results]
log(f"  检测延迟      {np.mean(early_vals):<10.1f} {np.std(early_vals):<10.1f} {np.min(early_vals):<10d} {np.max(early_vals):<10d}")

output={"config":{"W":W,"EP":EP,"WD":WD,"lr_enc":LR_ENC,"lr_head":LR_HEAD,"drop":DROP},
        "seeds":SEEDS,"results":all_results}
with open(f"{RES}/chronos_5seeds_final.json","w") as f:
    json.dump(output,f,indent=2,default=str)
log(f"\n保存: {RES}/chronos_5seeds_final.json")
log("DONE")
