# -*- coding: utf-8 -*-
"""Chronos-2 时序大模型正式消融实验。

架构: Chronos-2（d_model=768预训练，微调编码器）
配置: W=90, EP=50, lr_enc=5e-4, lr_vae=1e-3, wd=0.1（Chronos-2分支标准配置）
种子: [42, 123]（与历史消融一致）
数据: N-CMAPSS DS02, train[2,5,10,16,18]健康段, test[11,14,15,20]
阈值: 训练数据P95（统一方法论）
指标: AUC(late/full) + F1 + P/R + FPR/FNR + acc + 检测延迟

消融矩阵:
1. 完整方案(IN移除+VAE+FiLM) —— 基线
2. 移除VAE(确定性latent) —— 验证VAE在大模型上的必要性
3. 移除FiLM(无条件化) —— 验证FiLM在大模型上的必要性
4. 加回InstanceNorm —— 验证IN移除在大模型上的必要性（已有B实验，重跑统一评测）

注: W=90是因为Chronos-2的patch大小适合W=90。EP=50是Chronos-2标准配置。
   评测方法论（训练数据P95阈值+8指标）与iTrans消融一致。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

W=90; STR=60; EP=50; BS=64; LATENT=64; BETA=0.001; DROP=0.2; WD=0.1
SEEDS=[42, 123]

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg=load_config(None,{"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

# 数据加载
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
log(f"训练窗:{len(train_tensors)}, 通道:{N_CH}, 工况:{N_W}, 配置:W={W}/EP={EP}/wd={WD}")

# IdentityNorm（替代InstanceNorm）
class IdentityNorm(nn.Module):
    def forward(self,x,loc_scale=None):
        s=x.shape
        return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,loc_scale): return x

# 统一Head（支持VAE/FiLM消融）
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

N_S=N_CH
def run_chronos(config_name,seed,remove_in,use_vae,use_film,desc):
    global N_S
    log(f"\n--- {desc} (s{seed}) ---")
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    
    if remove_in:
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
    
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,DROP,use_vae,use_film).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":5e-4},
                           {"params":head.parameters(),"lr":1e-3}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_tensors))
        pipe.model.train();head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS];B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,mu,lv=head(h,conds)
                r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                if use_vae:
                    kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                    loss=r+BETA*kl
                else:
                    loss=r
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),1.0)
                opt.step()
        sch.step()
        if (ep+1)%10==0: log(f"    {config_name} s{seed} Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # === 训练阈值（从训练数据计算）===
    pipe.model.eval();head.eval()
    train_err=[]
    with torch.no_grad():
        for bi in range(0,len(train_tensors),32):
            idx=list(range(bi,min(bi+32,len(train_tensors))));B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            train_err.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    
    # === 评测（8指标）===
    all_s=[];all_y=[];all_yl=[];details=[]
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=window_ends(X.shape[0],W,1,STR)
        sc=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32];B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda() if use_film else None
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_=head(h,conds);sq=(ctxs-xh)**2
                sc.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        sc=np.array(sc[:len(wt)])
        all_s.extend(sc)
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        y=(wt+1)>=t_s;yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
        all_y.extend(y);all_yl.extend(yl)
        # 检测延迟
        consec=0;alarm=-1
        for i,e in enumerate(sc):
            if e>thr:consec+=1
            else:consec=0
            if consec>=3 and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else t_s
            d_val=int(wt_cyc[alarm]-t_s_cyc)
            details.append({"unit":u,"delay":d_val,"early":d_val<0})
        else:
            details.append({"unit":u,"delay":None,"early":False})
    
    all_s=np.asarray(all_s,dtype=np.float64)
    all_y=np.asarray(all_y,dtype=bool)
    all_yl=np.asarray(all_yl,dtype=bool)
    auc_l=roc_auc_score(all_yl,all_s) if len(np.unique(all_yl))>1 else 0
    auc_f=roc_auc_score(all_y,all_s) if len(np.unique(all_y))>1 else 0
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0
    rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0
    fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    n_early=sum(1 for d in details if d["early"])
    
    del pipe,head;torch.cuda.empty_cache()
    return {"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
            "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
            "fnr":float(fnr),"acc":float(acc),"n_early":n_early,
            "n_units":len(details),"seed":seed,"loss":float(loss.item()),
            "config":{"remove_in":remove_in,"use_vae":use_vae,"use_film":use_film,
                      "W":W,"EP":EP,"wd":WD,"lr_enc":"5e-4","lr_head":"1e-3"}}

# ============================================================
# 4配置 × 2种子 = 8次训练
# ============================================================
configs=[
    ("full",True,True,True,"完整方案(IN移除+VAE+FiLM)"),
    ("noVAE",True,False,True,"移除VAE(确定性)"),
    ("noFiLM",True,True,False,"移除FiLM(无条件)"),
    ("restoreIN",False,True,True,"加回InstanceNorm"),
]

all_results={}
for config_name,remove_in,use_vae,use_film,desc in configs:
    log(f"\n{'='*60}")
    log(f"=== {desc} ===")
    log(f"{'='*60}")
    seed_results=[]
    for seed in SEEDS:
        r=run_chronos(config_name,seed,remove_in,use_vae,use_film,desc)
        seed_results.append(r)
        log(f"  s{seed}: AUC={r['auc_late']:.4f} F1={r['f1']:.4f} FPR={r['fpr']:.4f} FNR={r['fnr']:.4f} acc={r['acc']:.4f} early={r['n_early']}/{r['n_units']}")
    all_results[config_name]={"desc":desc,"seeds":seed_results}
    auc_mean=np.mean([r["auc_late"] for r in seed_results])
    log(f"  2种子均值: AUC={auc_mean:.4f}")

# 汇总
log(f"\n{'='*70}")
log(f"=== Chronos-2 时序大模型消融实验汇总 ===")
log(f"{'='*70}")
full_mean=np.mean([r["auc_late"] for r in all_results["full"]["seeds"]])
log(f"{'配置':<25} {'s42 AUC':<10} {'s123 AUC':<10} {'均值':<10} {'vs完整':<10} {'F1均值':<8}")
log("-"*73)
for config_name,_,_,_,desc in configs:
    rs=all_results[config_name]["seeds"]
    s42=rs[0]["auc_late"];s123=rs[1]["auc_late"]
    mean=np.mean([r["auc_late"] for r in rs])
    f1m=np.mean([r["f1"] for r in rs])
    delta=mean-full_mean
    log(f"  {desc:<25} {s42:<10.4f} {s123:<10.4f} {mean:<10.4f} {delta:+.4f}    {f1m:<8.4f}")

log(f"\n=== 完整指标（2种子均值）===")
log(f"{'配置':<25} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*75)
for config_name,_,_,_,desc in configs:
    rs=all_results[config_name]["seeds"]
    al=np.mean([r["auc_late"] for r in rs]);af=np.mean([r["auc_full"] for r in rs])
    f1=np.mean([r["f1"] for r in rs]);fpr=np.mean([r["fpr"] for r in rs])
    fnr=np.mean([r["fnr"] for r in rs]);acc=np.mean([r["acc"] for r in rs])
    ne=int(np.mean([r["n_early"] for r in rs]))
    log(f"  {desc:<25} {al:<10.4f} {af:<10.4f} {f1:<8.4f} {fpr:<8.4f} {fnr:<8.4f} {acc:<8.4f} {ne}/4")

with open(f"{RES}/ablation_chronos_final.json","w") as f:
    json.dump(all_results,f,indent=2,default=str)
log(f"\n保存: {RES}/ablation_chronos_final.json")
log("DONE")
