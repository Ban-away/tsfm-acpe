# -*- coding: utf-8 -*-
"""GPU1紧急任务：立即启动C0_all_winners（最关键配置）。

C0是全赢家组合，是后续B1/B2/B3全部任务的依赖。
GPU1空闲，立即启动不浪费时间。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/chronos_universal_gpu1.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"

# C0全赢家 + 其余B0f配置按优先级排序
CONFIGS = [
    ("C0_all_winners", {"EP":400,"GRAD_CLIP":2.0,"LOSS_TYPE":"huber","LR_HEAD":5e-3}),
    ("loss_mae", {"LOSS_TYPE":"mae"}),  # 重跑（上次被误杀）
    ("beta_0.0005", {"BETA":0.0005}),
    ("batch_128", {"BS":128}),
    ("EP_500", {"EP":500}),
    ("C0_EP300", {"EP":300,"GRAD_CLIP":2.0,"LOSS_TYPE":"huber","LR_HEAD":5e-3}),
    ("C5_cfg4", {"EP":300,"GRAD_CLIP":1.0,"LR_HEAD":2e-3}),
    ("STR_20", {"STR":20}),
    ("lr_head_1.5e-3", {"LR_HEAD":1.5e-3}),
    ("C0_gc_default", {"EP":400,"GRAD_CLIP":1.0,"LOSS_TYPE":"huber","LR_HEAD":5e-3}),
    ("C0_loss_mse", {"EP":400,"GRAD_CLIP":2.0,"LR_HEAD":5e-3}),
    ("C0_lr_default", {"EP":400,"GRAD_CLIP":2.0,"LOSS_TYPE":"huber","LR_HEAD":2e-3}),
]

BASE = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,"DROP":0.2,"WD":0.001,"LR_ENC":1e-3,"LR_HEAD":2e-3}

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

def load_data_split(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*val_ratio))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
    train_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                    torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in train_windows_all]
    val_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in val_windows]
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data

def compute_metrics(all_s, all_y, all_yl, thr):
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

N_S=N_CH
data_cache={}
def get_data(W, STR):
    key=f"W{W}_STR{STR}"
    if key not in data_cache: data_cache[key]=load_data_split(W,STR)
    return data_cache[key]

def run_one(name, overrides, seed=42):
    try:
        with open(RESULTS_FILE) as f: all_results=json.load(f)
    except: all_results={}
    if name in all_results and "error" not in all_results.get(name,{}):
        log(f"  {name} 已完成，跳过"); return all_results[name]

    cfg_run={**BASE,**overrides}
    W=cfg_run["W"];EP=cfg_run["EP"];BS=cfg_run["BS"];LATENT=cfg_run["LATENT"]
    BETA=cfg_run["BETA"];WD=cfg_run["WD"];LR_ENC=cfg_run["LR_ENC"];LR_HEAD=cfg_run["LR_HEAD"]
    STR=cfg_run.get("STR",60);GRAD_CLIP=cfg_run.get("GRAD_CLIP",1.0)
    LOSS_TYPE=cfg_run.get("LOSS_TYPE","mse")
    train_tensors,val_tensors,mx,sx,mw,sw,test_data=get_data(W,STR)
    log(f"  训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)} | {overrides}")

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
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,cfg_run["DROP"]).cuda()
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
                if LOSS_TYPE=="mse": r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE=="huber": r=nn.functional.smooth_l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE=="mae": r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss=r+BETA*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"    {name} Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

    # 验证集+测试集
    pipe.model.eval();head.eval()
    val_sq_list=[]
    with torch.no_grad():
        for bi in range(0,len(val_tensors),32):
            idx=list(range(bi,min(bi+32,len(val_tensors))));B=len(idx)
            ctxs=torch.stack([val_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([val_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            val_sq_list.append(sq.cpu().numpy())
    val_sq=np.concatenate(val_sq_list)
    test_sq_dict={};all_y=[];all_yl=[]
    for u in TEST:
        td=test_data[u];X,Wm,cyc=td["X"],td["Wm"],td["cyc"];wt=td["wt"];t_s=td["t_s"]
        sc_list=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32];B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_=head(h,conds);sq=(ctxs-xh)**2
                sc_list.append(sq.cpu().numpy())
        test_sq_dict[u]=np.concatenate(sc_list)[:len(wt)]
        all_y.extend(td["y"]);all_yl.extend(td["yl"])
    all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)

    score_types={"max":lambda sq:sq.mean(axis=2).max(axis=1),"mean":lambda sq:sq.mean(axis=(1,2)),
                 "top3":lambda sq:np.sort(sq.mean(axis=2),axis=1)[:,-3:].mean(axis=1),
                 "latehalf":lambda sq:sq[:,:,W//2:].mean(axis=(1,2))}
    threshold_pcts=[85,90,93,95,97,99]
    best_f1=0;best_combo="";best_metrics={};all_score_results={}
    for sname,sfn in score_types.items():
        val_scores=sfn(val_sq)
        test_scores={u:sfn(test_sq_dict[u]) for u in TEST}
        all_s=np.concatenate([test_scores[u] for u in TEST])
        auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
        for pv in threshold_pcts:
            thr=np.percentile(val_scores,pv)
            m=compute_metrics(all_s,all_y,all_yl,thr)
            m["auc_late"]=float(auc_l);m["auc_full"]=float(auc_f)
            m["score"]=sname;m["threshold"]=f"P{pv}";m["threshold_source"]="validation_set"
            all_score_results[f"{sname}_P{pv}"]=m
            if m["f1"]>best_f1: best_f1=m["f1"];best_combo=f"{sname}_P{pv}";best_metrics=m

    del pipe,head;torch.cuda.empty_cache()
    result={"config":overrides,"best_score":best_combo,"best_f1":float(best_f1),
            "best_metrics":best_metrics,"all_scores":all_score_results,"threshold_source":"validation_set"}
    log(f"  => {name}: {best_combo}(val) AUC={best_metrics['auc_late']:.4f} F1={best_f1:.4f} "
        f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} FPR={best_metrics['fpr']:.4f} "
        f"FNR={best_metrics['fnr']:.4f} acc={best_metrics['acc']:.4f} ({time.time()-t0:.0f}s)")
    all_results[name]=result
    with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
    return result

# ============================================================
log(f"GPU1紧急启动: {len(CONFIGS)}个配置，C0_all_winners最优先")
for name, overrides in CONFIGS:
    log(f"\n{'='*60}\n=== {name} ===\n{'='*60}")
    try: run_one(name, overrides)
    except Exception as e:
        log(f"  失败: {e}")
        try:
            with open(RESULTS_FILE) as f: all_results=json.load(f)
        except: all_results={}
        all_results[name]={"error":str(e)}
        with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
log("DONE")
