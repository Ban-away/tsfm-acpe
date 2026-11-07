# -*- coding: utf-8 -*-
"""Chronos-2 最终配置探索：W=60/EP=300/wd=0.001，找最优配置。

当前Chronos-2用W=90/EP=50/wd=0.1，AUC=0.965, F1=0.700。
iTrans用W=60/EP=300/wd=0.001，AUC=0.986, F1=0.882。
尝试用iTrans最优配置跑Chronos-2，看能否提升。

探索策略：
1. W=60/EP=300/wd=0.001/dropout=0.2（直接用iTrans最优配置）
2. 如果不行，尝试W=60/EP=150/wd=0.001（折中EP）
3. 如果还不行，尝试W=90/EP=300/wd=0.001（W保持90但EP和wd改进）

每个配置跑seed=42，看AUC和F1。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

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
    def __init__(self,ns,dm,win,lat,cond_dim,drop,use_vae=True,use_film=True):
        super().__init__()
        self.use_vae=use_vae;self.use_film=use_film
        enc_dim=ns*dm
        if use_vae:
            self.to_mu=nn.Linear(enc_dim,lat);self.to_logvar=nn.Linear(enc_dim,lat)
        else:
            self.to_z=nn.Sequential(nn.Linear(enc_dim,lat),nn.GELU(),nn.Dropout(drop))
        if use_film:
            self.film=nn.Linear(cond_dim,lat*2)
        self.from_latent=nn.Linear(lat,enc_dim);self.recon=nn.Linear(dm,win)
        self.ns=ns;self.dm=dm
    def forward(self,h,cond=None):
        B=h.shape[0]//self.ns
        pooled=h[:,:-2,:].mean(dim=1).reshape(B,self.ns,self.dm)
        flat=pooled.reshape(B,-1)
        if self.use_vae:
            mu=self.to_mu(flat);lv=self.to_logvar(flat)
            z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        else:
            mu=None;lv=None;z=self.to_z(flat)
        if self.use_film and cond is not None:
            gp=self.film(cond);g,b=gp.chunk(2,dim=-1)
            z=z*(1+g)+b
        h_dec=self.from_latent(z).reshape(B,self.ns,self.dm)
        return self.recon(h_dec),mu,lv

def load_data(W, STR):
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
    return train_tensors, mx, sx, mw, sw, test_data

N_S=N_CH
def run_chronos(W, STR, EP, WD, LR_ENC, LR_HEAD, DROP, seed=42):
    global N_S
    train_tensors, mx, sx, mw, sw, test_data = load_data(W, STR)
    log(f"  训练窗:{len(train_tensors)} W={W} STR={STR} EP={EP} WD={WD} lr_enc={LR_ENC} lr_head={LR_HEAD} drop={DROP}")
    
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    # 移除InstanceNorm
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod,InstanceNorm):
            parts=nm.split('.');parent=pipe.model
            for p in parts[:-1]:parent=getattr(parent,p)
            setattr(parent,parts[-1],IdentityNorm())
    pipe.model.train()
    
    # 探测形状
    ud0=adapter.load_unit(2)
    ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
    gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
    with torch.enable_grad():
        h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S,_,D_M=h0.shape
    
    BS=64;LATENT=64;BETA=0.001
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,DROP,True,True).cuda()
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
        if (ep+1)%50==0 or ep==0: log(f"    Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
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
    all_s=[];all_y=[];all_yl=[]
    for u in TEST:
        td=test_data[u];X,Wm,cyc=td["X"],td["Wm"],td["cyc"];wt=td["wt"]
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
    r={"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
       "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
       "fnr":float(fnr),"acc":float(acc),"loss":float(loss.item()),
       "config":{"W":W,"EP":EP,"WD":WD,"lr_enc":LR_ENC,"lr_head":LR_HEAD,"drop":DROP}}
    log(f"  => AUC={auc_l:.4f} F1={f1:.4f} FPR={fpr:.4f} FNR={fnr:.4f} acc={acc:.4f} ({time.time()-t0:.0f}s)")
    return r

# ============================================================
# 配置探索（从iTrans最优配置开始，逐步调整）
# ============================================================
configs=[
    # 1. 直接用iTrans最优配置
    ("cfg1_iTrans最优", 60, 60, 300, 0.001, 5e-4, 1e-3, 0.2),
    # 2. EP=150折中（如果EP=300太慢或过拟合）
    ("cfg2_EP150", 60, 60, 150, 0.001, 5e-4, 1e-3, 0.2),
    # 3. W=90保持但EP=300/wd=0.001
    ("cfg3_W90_EP300", 90, 60, 300, 0.001, 5e-4, 1e-3, 0.2),
    # 4. W=60/EP=300但lr更激进
    ("cfg4_lr1e-3", 60, 60, 300, 0.001, 1e-3, 2e-3, 0.2),
]

results={}
for name, W, STR, EP, WD, LR_ENC, LR_HEAD, DROP in configs:
    log(f"\n{'='*60}")
    log(f"=== {name} ===")
    log(f"{'='*60}")
    try:
        r=run_chronos(W, STR, EP, WD, LR_ENC, LR_HEAD, DROP)
        results[name]=r
    except Exception as e:
        log(f"  失败: {e}")
        results[name]={"error":str(e)}

# 汇总
log(f"\n{'='*70}")
log(f"=== Chronos-2 配置探索汇总 ===")
log(f"{'='*70}")
log(f"{'配置':<20} {'W':<4} {'EP':<5} {'WD':<8} {'AUC':<8} {'F1':<8} {'漏报率':<8} {'误报率':<8} {'acc':<8}")
log("-"*75)
# 基线（之前的结果）
log(f"  {'基线(W90/EP50/wd0.1)':<20} {'90':<4} {'50':<5} {'0.1':<8} {'0.965':<8} {'0.700':<8} {'0.441':<8} {'0.089':<8} {'0.664':<8}")
for name in [n for n,_ in configs]:
    r=results.get(name,{})
    if "error" in r:
        log(f"  {name:<20} {r['error']}")
    else:
        c=r["config"]
        log(f"  {name:<20} {c['W']:<4} {c['EP']:<5} {c['WD']:<8} {r['auc_late']:<8.4f} {r['f1']:<8.4f} {r['fnr']:<8.4f} {r['fpr']:<8.4f} {r['acc']:<8.4f}")
log(f"\n  iTrans参照: W=60/EP=300/wd=0.001  AUC=0.986 F1=0.882 FNR=0.180 FPR=0.115 acc=0.839")

with open(f"{RES}/chronos_config_explore.json","w") as f:
    json.dump(results,f,indent=2,default=str)
log(f"\n保存: {RES}/chronos_config_explore.json")
log("DONE")
