# -*- coding: utf-8 -*-
"""B2消融实验脚本（独立，不修改chronos_universal_val.py）。
用C0配置(combo_mae_lr5e-3)在Chronos-2架构上做消融。

消融配置：
  full: 完整方案（VAE+FiLM+重构+IdentityNorm）— 基准
  noVAE: 移除VAE（z=mu确定性，不用KL）
  noFiLM: 移除FiLM（不用工况条件化）
  restoreIN: 加回InstanceNorm（不替换为IdentityNorm）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--ablations", type=str, default="full,noVAE,noFiLM,restoreIN")
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/ablation_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

# C0配置
CFG = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,
       "WD":0.001,"LR_ENC":1e-3,"LR_HEAD":5e-3,"GRAD_CLIP":1.0,"LOSS_TYPE":"mae"}

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHeadAblation(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, ablation="full"):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.ablation = ablation

    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)

        if self.ablation == "noVAE":
            z = mu  # 确定性latent，不reparameterize
        else:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)

        if self.ablation != "noFiLM":
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b

        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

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
    return train_tensors,val_tensors,mx,sx,mw,sw,test_data

def compute_all_metrics(all_s, all_y, all_yl, thr):
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

N_S=N_CH
W=CFG["W"];STR=CFG["STR"];EP=CFG["EP"];BS=CFG["BS"];LATENT=CFG["LATENT"]
BETA=CFG["BETA"];WD=CFG["WD"];LR_ENC=CFG["LR_ENC"];LR_HEAD=CFG["LR_HEAD"]
GRAD_CLIP=CFG["GRAD_CLIP"];LOSS_TYPE=CFG["LOSS_TYPE"]
train_tensors,val_tensors,mx,sx,mw,sw,test_data=load_data_split(W,STR)

def run_one(ablation, seed=42):
    try:
        with open(RESULTS_FILE) as f: all_results=json.load(f)
    except: all_results={}
    name = f"ablation_{ablation}"
    if name in all_results and "best_composite" in all_results.get(name,{}):
        log(f"  {name} 已完成，跳过"); return

    log(f"  训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)} ablation={ablation}")
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")

    # restoreIN消融：不替换InstanceNorm
    if ablation != "restoreIN":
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
    head=UnifiedHeadAblation(N_S,D_M,W,LATENT,N_W,ablation).cuda()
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
                if ablation=="noVAE":
                    loss=r  # 不用KL
                else:
                    kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                    loss=r+BETA*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"    {ablation} Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

    pipe.model.eval();head.eval()
    score_types={"max":lambda sq:sq.mean(axis=2).max(axis=1),
                 "mean":lambda sq:sq.mean(axis=(1,2)),
                 "top3":lambda sq:np.sort(sq.mean(axis=2),axis=1)[:,-3:].mean(axis=1),
                 "latehalf":lambda sq:sq[:,:,W//2:].mean(axis=(1,2))}
    threshold_pcts=[85,90,93,95,97,99]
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

    # 5指标综合得分（AUC_late+AUC_full+F1+acc+(1-FPR)）/5，固定max×6阈值
    best_composite=-1;best_combo="";best_metrics={};all_score_results={}
    for pv in threshold_pcts:
        sfn=score_types["max"]  # 固定max分数
        val_scores=sfn(val_sq)
        test_scores={u:sfn(test_sq_dict[u]) for u in TEST}
        all_s=np.concatenate([test_scores[u] for u in TEST])
        auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
        thr=np.percentile(val_scores,pv)
        m=compute_all_metrics(all_s,all_y,all_yl,thr)
        m["auc_late"]=float(auc_l);m["auc_full"]=float(auc_f)
        m["score"]="max";m["threshold"]=f"P{pv}";m["threshold_source"]="validation_set"
        combo=f"max_P{pv}";all_score_results[combo]=m
        composite=(m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite"]=float(composite)
        if composite>best_composite: best_composite=composite;best_combo=combo;best_metrics=m

    del pipe,head;torch.cuda.empty_cache()
    result={"ablation":ablation,"config":CFG,"final_loss":float(loss.item()),
            "best_score":best_combo,"best_composite":float(best_composite),
            "best_metrics":best_metrics,"all_scores":all_score_results,
            "threshold_source":"validation_set"}
    log(f"  => {name} {best_combo}(val) 综合={best_composite:.4f} "
        f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
        f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} acc={best_metrics['acc']:.4f} "
        f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} ({time.time()-t0:.0f}s)")
    all_results[name]=result
    with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)

ablations = args.ablations.split(",")
log(f"GPU{args.gpu}: B2消融实验，{len(ablations)}个配置: {ablations}")
for abl in ablations:
    abl=abl.strip()
    log(f"\n{'='*60}\n=== ablation_{abl} ===\n{'='*60}")
    try: run_one(abl, seed=args.seed)
    except Exception as e:
        log(f"  失败: {e}")
        import traceback; log(traceback.format_exc()[:300])
log("DONE")
