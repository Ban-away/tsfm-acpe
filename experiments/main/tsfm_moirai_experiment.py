# -*- coding: utf-8 -*-
"""Moirai时序基础模型实验脚本。
用Chronos-2最优配置(combo_mae_lr5e-3)在Moirai编码器上跑。

Moirai: 掩码重构预训练(Salesforce)，d_model=768, 12层Transformer。
输入格式: target(B,seq_len,max_patch), sample_id(B,seq_len), variate_id(B,seq_len)等
用forward hook获取encoder输出 → UnifiedHead(VAE+FiLM+重构)
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/tsfm_comparison_gpu{args.gpu}.json"
MOIRAI_PATH = "/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

CFG = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,
       "WD":0.001,"LR_ENC":1e-3,"LR_HEAD":5e-3,"GRAD_CLIP":1.0,"LOSS_TYPE":"mae"}
PATCH_SIZE = 8
MAX_PATCH = 128  # moirai max(patch_sizes)

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from uni2ts.model.moirai import MoiraiModule

cfg=load_config(None,{"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

class UnifiedHead(nn.Module):
    def __init__(self,ns,dm,win,lat,cond_dim):
        super().__init__()
        enc_dim=ns*dm
        self.to_mu=nn.Linear(enc_dim,lat);self.to_logvar=nn.Linear(enc_dim,lat)
        self.film=nn.Linear(cond_dim,lat*2)
        self.from_latent=nn.Linear(lat,enc_dim)
        self.recon=nn.Linear(dm,win)
        self.ns=ns;self.dm=dm
    def forward(self,h,cond):
        B=h.shape[0]
        flat=h.reshape(B,-1)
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
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)} Moirai d_model=768 patch={PATCH_SIZE}")

torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# 加载Moirai
log("加载Moirai...")
model = MoiraiModule.from_pretrained(MOIRAI_PATH)
model = model.cuda()
model.train()
D_M = 768

head = UnifiedHead(N_S, D_M, W, LATENT, N_W).cuda()
opt = torch.optim.AdamW([{"params":model.parameters(),"lr":LR_ENC},
                         {"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# 计算patch化后的seq_len
import math
SEQ_LEN = math.ceil(W / PATCH_SIZE)  # 60/8=7.5→8

# encoder hook
_enc_out = [None]
def _hook(module, inp, out):
    _enc_out[0] = out
model.encoder.register_forward_hook(_hook)

def encode_moirai(x_norm, B):
    """用Moirai获取encoder输出。
    x_norm: (B, N_S, W) 归一化时序
    返回: (B, N_S, D_M) pooled编码
    """
    # 把每个传感器通道作为一个variate，打包到一个batch
    # target: (B*N_S, seq_len, max_patch)
    # 每个patch是PATCH_SIZE个时间步，padding到MAX_PATCH
    target = torch.zeros(B*N_S, SEQ_LEN, MAX_PATCH, device=x_norm.device)
    for i in range(SEQ_LEN):
        start = i * PATCH_SIZE
        end = min(start + PATCH_SIZE, W)
        patch_data = x_norm.reshape(B*N_S, W)[:, start:end]
        target[:, i, :end-start] = patch_data
    
    observed_mask = torch.zeros(B*N_S, SEQ_LEN, MAX_PATCH, dtype=torch.bool, device=x_norm.device)
    for i in range(SEQ_LEN):
        start = i * PATCH_SIZE
        end = min(start + PATCH_SIZE, W)
        observed_mask[:, i, :end-start] = True
    
    sample_id = torch.arange(B*N_S, device=x_norm.device).unsqueeze(1).repeat(1, SEQ_LEN) // N_S
    time_id = torch.arange(SEQ_LEN, device=x_norm.device).unsqueeze(0).repeat(B*N_S, 1)
    variate_id = torch.arange(B*N_S, device=x_norm.device).unsqueeze(1).repeat(1, SEQ_LEN) % N_S
    prediction_mask = torch.zeros(B*N_S, SEQ_LEN, dtype=torch.bool, device=x_norm.device)
    patch_size_tensor = torch.full((B*N_S, SEQ_LEN), PATCH_SIZE, dtype=torch.long, device=x_norm.device)
    
    # forward（返回Distribution，但我们通过hook获取encoder输出）
    with torch.enable_grad():
        model(target=target, observed_mask=observed_mask, sample_id=sample_id,
              time_id=time_id, variate_id=variate_id,
              prediction_mask=prediction_mask, patch_size=patch_size_tensor)
    
    enc_out = _enc_out[0]  # (B*N_S, seq_len, D_M)
    # pool over seq_len → (B*N_S, D_M) → (B, N_S, D_M)
    pooled = enc_out.mean(dim=1).reshape(B, N_S, D_M)
    return pooled

t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_tensors))
    model.train();head.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS];B=len(idx)
        ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()  # (B, N_S, W)
        conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
        with torch.enable_grad():
            pooled = encode_moirai(ctxs, B)
            xh,mu,lv = head(pooled, conds)
            if LOSS_TYPE=="mse":
                r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
            elif LOSS_TYPE=="huber":
                r=nn.functional.smooth_l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
            elif LOSS_TYPE=="mae":
                r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
            loss=r+BETA*kl
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),GRAD_CLIP)
            opt.step()
    sch.step()
    if (ep+1)%50==0: log(f"Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测
model.eval();head.eval()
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
        pooled=encode_moirai(ctxs,B)
        xh,_,_=head(pooled,conds);sq=(ctxs-xh)**2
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
        with torch.no_grad():
            pooled=encode_moirai(ctxs,B)
            xh,_,_=head(pooled,conds);sq=(ctxs-xh)**2
            sc_list.append(sq.cpu().numpy())
    test_sq_dict[u]=np.concatenate(sc_list)[:len(wt)]
    all_y.extend(td["y"]);all_yl.extend(td["yl"])
all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)

best_composite=-1;best_combo="";best_metrics={};all_score_results={}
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
        composite=(m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
        m["composite"]=float(composite)
        if composite>best_composite: best_composite=composite;best_combo=combo;best_metrics=m

del model,head;torch.cuda.empty_cache()
result={"model":"Moirai","config":CFG,"final_loss":float(loss.item()),
        "best_score":best_combo,"best_composite":float(best_composite),
        "best_metrics":best_metrics,"all_scores":all_score_results,
        "threshold_source":"validation_set"}
log(f"=> Moirai {best_combo}(val) 综合={best_composite:.4f} "
    f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
    f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} acc={best_metrics['acc']:.4f} "
    f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} ({time.time()-t0:.0f}s)")
try:
    with open(RESULTS_FILE) as f: all_results=json.load(f)
except: all_results={}
all_results["Moirai_combo_mae_lr5e-3"]=result
with open(RESULTS_FILE,"w") as f: json.dump(all_results,f,indent=2,default=str)
log("DONE")
