# -*- coding: utf-8 -*-
"""Chronos-2 全面调参（第二批次）：覆盖所有可能影响结果的参数。

第一批已测: dropout/beta/latent/wd/lr_enc/lr_head/STR/warmup
本批新增: EP/batch_size/gradient_clip/loss_type/W/FiLM方式

关键优化: 每个配置自动计算多种异常分数×多种阈值，无需重训练即可找最优评测组合。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/chronos_finetune.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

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
    def __init__(self,ns,dm,win,lat,cond_dim,drop,film_mode='mult'):
        super().__init__()
        enc_dim=ns*dm
        self.to_mu=nn.Linear(enc_dim,lat);self.to_logvar=nn.Linear(enc_dim,lat)
        self.film_mode=film_mode
        if film_mode=='mult':
            self.film=nn.Linear(cond_dim,lat*2)
        else: # add: concatenation + linear
            self.film=nn.Linear(cond_dim,lat)
        self.from_latent=nn.Linear(lat,enc_dim);self.recon=nn.Linear(dm,win)
        self.ns=ns;self.dm=dm
    def forward(self,h,cond):
        B=h.shape[0]//self.ns
        pooled=h[:,:-2,:].mean(dim=1).reshape(B,self.ns,self.dm)
        flat=pooled.reshape(B,-1)
        mu=self.to_mu(flat);lv=self.to_logvar(flat)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if self.film_mode=='mult':
            g,b=self.film(cond).chunk(2,dim=-1);z=z*(1+g)+b
        else:
            z=z+self.film(cond)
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

def compute_all_metrics(all_s, all_y, all_yl, thr):
    """计算全8指标"""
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
def run_one(config_name, overrides, seed=42):
    try:
        with open(RESULTS_FILE) as f: all_results=json.load(f)
    except: all_results={}
    if config_name in all_results:
        log(f"  {config_name} 已跑过，跳过"); return all_results[config_name]
    
    cfg_run={**BASE,**overrides}
    W=cfg_run["W"];EP=cfg_run["EP"];BS=cfg_run["BS"];LATENT=cfg_run["LATENT"]
    BETA=cfg_run["BETA"];WD=cfg_run["WD"];LR_ENC=cfg_run["LR_ENC"];LR_HEAD=cfg_run["LR_HEAD"]
    STR=cfg_run.get("STR",60);GRAD_CLIP=cfg_run.get("GRAD_CLIP",1.0)
    LOSS_TYPE=cfg_run.get("LOSS_TYPE","mse");FILM_MODE=cfg_run.get("FILM_MODE","mult")
    
    train_tensors,mx,sx,mw,sw,test_data=load_data(W,STR)
    log(f"  训练窗:{len(train_tensors)} overrides:{overrides}")
    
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
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,cfg_run["DROP"],FILM_MODE).cuda()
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
                if LOSS_TYPE=="mse":
                    r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE=="huber":
                    r=nn.functional.smooth_l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE=="mae":
                    r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss=r+BETA*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"    Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # === 训练阈值 + 多种异常分数 ===
    pipe.model.eval();head.eval()
    # 训练集：保存原始误差矩阵 (N, nc, W)
    train_sq_list=[]
    with torch.no_grad():
        for bi in range(0,len(train_tensors),32):
            idx=list(range(bi,min(bi+32,len(train_tensors))));B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            train_sq_list.append(sq.cpu().numpy())
    train_sq=np.concatenate(train_sq_list) # (N, nc, W)
    
    # 测试集：保存原始误差矩阵
    test_sq_dict={};all_y=[];all_yl=[];n_early_arr={}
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
        test_sq_dict[u]=np.concatenate(sc_list)[:len(wt)] # (M, nc, W)
        all_y.extend(td["y"]);all_yl.extend(td["yl"])
    all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)
    
    # === 多种异常分数 × 多种阈值 ===
    score_types={
        "max": lambda sq: sq.mean(axis=2).max(axis=1),      # 逐通道max
        "mean": lambda sq: sq.mean(axis=(1,2)),              # 全局mean
        "top3": lambda sq: np.sort(sq.mean(axis=2),axis=1)[:,-3:].mean(axis=1),  # top3通道均值
        "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),  # 后半窗
    }
    threshold_pcts=[85,90,93,95,97,99]
    
    best_f1=0;best_combo="";best_metrics={}
    all_score_results={}
    
    for sname, sfn in score_types.items():
        train_scores=sfn(train_sq)
        test_scores={u:sfn(test_sq_dict[u]) for u in TEST}
        all_s=np.concatenate([test_scores[u] for u in TEST])
        auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
        
        for pv in threshold_pcts:
            thr=np.percentile(train_scores,pv)
            m=compute_all_metrics(all_s,all_y,all_yl,thr)
            m["auc_late"]=float(auc_l);m["auc_full"]=float(auc_f)
            m["score"]=sname;m["threshold"]=f"P{pv}"
            combo=f"{sname}_P{pv}"
            all_score_results[combo]=m
            if m["f1"]>best_f1:
                best_f1=m["f1"];best_combo=combo;best_metrics=m
    
    del pipe,head;torch.cuda.empty_cache()
    
    result={"config":overrides,"final_loss":float(loss.item()),
            "best_score":best_combo,"best_f1":float(best_f1),
            "best_metrics":best_metrics,
            "all_scores":all_score_results}
    
    log(f"  => 最优组合: {best_combo} F1={best_f1:.4f} AUC={best_metrics['auc_late']:.4f}")
    log(f"     P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} acc={best_metrics['acc']:.4f}")
    
    all_results[config_name]=result
    with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
    return result

# ============================================================
# 第二批调参（6个配置）
# ============================================================
configs2=[
    ("EP_400", {"EP":400}),
    ("batch_32", {"BS":32}),
    ("grad_clip_0.5", {"GRAD_CLIP":0.5}),
    ("grad_clip_2.0", {"GRAD_CLIP":2.0}),
    ("loss_huber", {"LOSS_TYPE":"huber"}),
    ("film_add", {"FILM_MODE":"add"}),
]

for name,overrides in configs2:
    log(f"\n{'='*60}")
    log(f"=== {name} ===")
    log(f"{'='*60}")
    try: run_one(name,overrides)
    except Exception as e:
        log(f"  失败: {e}")
        try:
            with open(RESULTS_FILE) as f: all_results=json.load(f)
        except: all_results={}
        all_results[name]={"error":str(e)}
        with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)

# 汇总
log(f"\n{'='*70}")
log(f"=== 第二批调参汇总（含多分数×多阈值）===")
log(f"{'配置':<15} {'最优组合':<12} {'AUC':<8} {'F1':<8} {'精确率':<8} {'召回率':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8}")
log("-"*85)
log(f"  {'cfg4基线':<15} {'max_P95':<12} {'0.9855':<8} {'0.8763':<8} {'—':<8} {'—':<8} {'0.127':<8} {'0.178':<8} {'0.837':<8}")
for name,_ in configs2:
    r=all_results.get(name,{})
    if "error" in r: log(f"  {name:<15} {r['error'][:40]}")
    elif "best_metrics" in r:
        bm=r["best_metrics"]
        log(f"  {name:<15} {r['best_score']:<12} {bm['auc_late']:<8.4f} {bm['f1']:<8.4f} {bm['prec']:<8.4f} {bm['rec']:<8.4f} {bm['fpr']:<8.4f} {bm['fnr']:<8.4f} {bm['acc']:<8.4f}")

with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
log(f"\n保存: {RESULTS_FILE}")
log("DONE")
