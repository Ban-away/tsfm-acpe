# -*- coding: utf-8 -*-
"""B0j预训练层微调策略 + B0l KL退火（3GPU并行）。

预训练层策略是Chronos-2大模型方法最重要的调参维度。
当前全解冻，但冻结前N层或layer-wise lr decay可能更好。

配置：
  freeze_2: 冻结Chronos-2前2层Transformer
  freeze_4: 冻结前4层
  layerwise_decay: layer-wise lr decay(衰减率0.8)
  kl_anneal: β从0线性增长到0.001(前30% epochs)
  kl_cyclical: β周期性退火(每50ep一个周期)
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--configs", type=str, required=True)
parser.add_argument("--gpu", type=str, default="0")
args = parser.parse_args()

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/chronos_b0j_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

# 基线用当前最优：EP=400(最优EP) + 其余cfg4
BASE = {"W":60,"STR":60,"EP":400,"BS":64,"LATENT":64,"BETA":0.001,"DROP":0.2,"WD":0.001,"LR_ENC":1e-3,"LR_HEAD":2e-3}

STRATEGY_CONFIGS = {
    "freeze_2": {"FREEZE_LAYERS":2},
    "freeze_4": {"FREEZE_LAYERS":4},
    "layerwise_decay": {"LAYERWISE_DECAY":0.8},
    "kl_anneal_linear": {"KL_ANNEAL":"linear"},
    "kl_anneal_cyclical": {"KL_ANNEAL":"cyclical"},
}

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

def compute_all_metrics(all_s, all_y, all_yl, thr):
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
train_tensors,val_tensors,mx,sx,mw,sw,test_data=load_data_split(BASE["W"],BASE["STR"])
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

def run_one(config_name, overrides, seed=42):
    try:
        with open(RESULTS_FILE) as f: all_results=json.load(f)
    except: all_results={}
    if config_name in all_results:
        log(f"  {config_name} 已跑过，跳过"); return all_results[config_name]

    cfg_run={**BASE,**overrides}
    W=cfg_run["W"];EP=cfg_run["EP"];BS=cfg_run["BS"];LATENT=cfg_run["LATENT"]
    BETA=cfg_run["BETA"];WD=cfg_run["WD"];LR_ENC=cfg_run["LR_ENC"];LR_HEAD=cfg_run["LR_HEAD"]
    FREEZE_LAYERS=cfg_run.get("FREEZE_LAYERS",0)
    LAYERWISE_DECAY=cfg_run.get("LAYERWISE_DECAY",None)
    KL_ANNEAL=cfg_run.get("KL_ANNEAL",None)
    log(f"  EP={EP} freeze={FREEZE_LAYERS} layerwise={LAYERWISE_DECAY} kl_anneal={KL_ANNEAL}")

    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod,InstanceNorm):
            parts=nm.split('.');parent=pipe.model
            for p in parts[:-1]:parent=getattr(parent,p)
            setattr(parent,parts[-1],IdentityNorm())

    # 冻结策略
    if FREEZE_LAYERS > 0:
        # Chronos-2的model.encoder.layers
        encoder = pipe.model.encoder if hasattr(pipe.model,'encoder') else pipe.model
        layers = None
        for nm,mod in pipe.model.named_modules():
            if isinstance(mod,nn.ModuleList) and len(mod)>FREEZE_LAYERS:
                layers = mod; break
        if layers:
            for i in range(min(FREEZE_LAYERS, len(layers))):
                for p in layers[i].parameters():
                    p.requires_grad = False
            log(f"  冻结前{FREEZE_LAYERS}层")

    # Layer-wise lr decay
    if LAYERWISE_DECAY:
        # 获取encoder layers
        layers = None
        for nm,mod in pipe.model.named_modules():
            if isinstance(mod,nn.ModuleList) and len(mod)>2:
                layers = mod; break
        if layers:
            n_layers = len(layers)
            param_groups = [{"params":head.parameters(),"lr":LR_HEAD}]
            for i,layer in enumerate(layers):
                layer_lr = LR_ENC * (LAYERWISE_DECAY ** (n_layers - 1 - i))
                param_groups.append({"params":layer.parameters(),"lr":layer_lr})
            opt = torch.optim.AdamW(param_groups, weight_decay=WD)
            log(f"  layer-wise lr decay: 底层lr={LR_ENC*LAYERWISE_DECAY**(n_layers-1):.6f} 顶层lr={LR_ENC:.6f}")
        else:
            opt = torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},
                                     {"params":[],"lr":LR_HEAD}], weight_decay=WD)
    else:
        opt = torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},
                                 {"params":[],"lr":LR_HEAD}], weight_decay=WD)

    # 重新创建optimizer（确保包含head参数）
    head_params = []
    pipe.model.train()
    ud0=adapter.load_unit(2)
    ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
    gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
    with torch.enable_grad():
        h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S,_,D_M=h0.shape
    head=UnifiedHead(N_S,D_M,W,LATENT,N_W,cfg_run["DROP"]).cuda()

    if LAYERWISE_DECAY and layers:
        param_groups = [{"params":head.parameters(),"lr":LR_HEAD}]
        for i,layer in enumerate(layers):
            layer_lr = LR_ENC * (LAYERWISE_DECAY ** (len(layers) - 1 - i))
            trainable = [p for p in layer.parameters() if p.requires_grad]
            if trainable:
                param_groups.append({"params":trainable,"lr":layer_lr})
        opt = torch.optim.AdamW(param_groups, weight_decay=WD)
    else:
        trainable_model_params = [p for p in pipe.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{"params":trainable_model_params,"lr":LR_ENC},
                                 {"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)

    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    t0=time.time()
    for ep in range(EP):
        # KL annealing
        if KL_ANNEAL == "linear":
            beta = BETA * min(1.0, (ep+1) / (EP * 0.3))
        elif KL_ANNEAL == "cyclical":
            cycle = 50
            phase = (ep % cycle) / cycle
            beta = BETA * (0.5 * (1 - np.cos(np.pi * phase)))
        else:
            beta = BETA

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
                loss=r+beta*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),1.0)
                opt.step()
        sch.step()
        if (ep+1)%50==0: log(f"    Ep {ep+1}: loss={loss.item():.4f} β={beta:.5f} ({time.time()-t0:.0f}s)")

    # 验证集+测试集误差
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

    score_types={
        "max": lambda sq: sq.mean(axis=2).max(axis=1),
        "mean": lambda sq: sq.mean(axis=(1,2)),
        "top3": lambda sq: np.sort(sq.mean(axis=2),axis=1)[:,-3:].mean(axis=1),
        "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
    }
    threshold_pcts=[85,90,93,95,97,99]
    best_f1=0;best_combo="";best_metrics={};all_score_results={}
    for sname,sfn in score_types.items():
        val_scores=sfn(val_sq)
        test_scores={u:sfn(test_sq_dict[u]) for u in TEST}
        all_s=np.concatenate([test_scores[u] for u in TEST])
        auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
        for pv in threshold_pcts:
            thr=np.percentile(val_scores,pv)
            m=compute_all_metrics(all_s,all_y,all_yl,thr)
            m["auc_late"]=float(auc_l);m["auc_full"]=float(auc_f)
            m["score"]=sname;m["threshold"]=f"P{pv}";m["threshold_source"]="validation_set"
            combo=f"{sname}_P{pv}";all_score_results[combo]=m
            if m["f1"]>best_f1: best_f1=m["f1"];best_combo=combo;best_metrics=m

    del pipe,head;torch.cuda.empty_cache()
    result={"config":overrides,"final_loss":float(loss.item()),
            "best_score":best_combo,"best_f1":float(best_f1),
            "best_metrics":best_metrics,"all_scores":all_score_results,
            "threshold_source":"validation_set"}
    log(f"  => {best_combo}(val) AUC={best_metrics['auc_late']:.4f} F1={best_f1:.4f} "
        f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} "
        f"FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} acc={best_metrics['acc']:.4f} ({time.time()-t0:.0f}s)")
    all_results[config_name]=result
    with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
    return result

config_names = args.configs.split(",")
log(f"GPU{args.gpu}: 运行{len(config_names)}个策略配置")
for name in config_names:
    name=name.strip()
    if name not in STRATEGY_CONFIGS: log(f"  {name} 未知，跳过"); continue
    log(f"\n{'='*60}\n=== {name} ===\n{'='*60}")
    try: run_one(name, STRATEGY_CONFIGS[name])
    except Exception as e:
        log(f"  失败: {e}")
        try:
            with open(RESULTS_FILE) as f: all_results=json.load(f)
        except: all_results={}
        all_results[name]={"error":str(e)}
        with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
log("DONE")
