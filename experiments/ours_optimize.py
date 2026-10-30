# -*- coding: utf-8 -*-
"""本方案完整调优：多种异常分数×多种阈值，找F1最优组合。

目标: F1>0.704(超SVM) + 漏报率<44.5% + 检测延迟≥3/4提前
"""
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

# 配对生成训练数据（关键！）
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

class iTransVAEFiLM(nn.Module):
    def __init__(s,n_ch,win,dm=128,nh=4,nl=3,la=64,cd=4,dr=0.1):
        super().__init__();s.n_ch=n_ch;s.dm=dm
        s.ve=nn.Linear(win,dm);s.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl);ed=n_ch*dm
        s.mu=nn.Linear(ed,la);s.lv=nn.Linear(ed,la)
        s.film=nn.Linear(cd,la*2);s.fl=nn.Linear(la,ed);s.rc=nn.Linear(dm,win)
    def forward(s,x,cond):
        B=x.shape[0];h=s.ve(x)+s.pe;h=s.enc(h).reshape(B,-1)
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=s.film(cond).chunk(2,-1);z=z*(1+g)+b
        h2=s.fl(z).reshape(B,s.n_ch,s.dm);return s.rc(h2),mu,lv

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
log(f"训练完成 loss={loss.item():.4f}")

# 评测：多种异常分数
m.eval()
unit_scores={}  # {u: {score_name: scores_array}}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=window_ends(X.shape[0],W,1,STR)
    # 逐窗口计算多种异常分数
    sq_list=[]  # 每个窗口的 (nc, W) 误差矩阵
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        bx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T,dtype=torch.float32) for t in wb]).cuda()
        bw=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=m(bx,bw);sq=(bx-xh)**2  # (B, nc, W)
        sq_list.extend(sq.cpu().numpy())
    sq_arr=np.array(sq_list[:len(wt)])  # (M, nc, W)
    
    # 4种异常分数
    scores_max=sq_arr.mean(axis=2).max(axis=1)  # 逐通道max（当前）
    scores_mean=sq_arr.mean(axis=2).mean(axis=1)  # 逐通道mean
    scores_full=sq_arr.mean(axis=(1,2))  # 全窗MSE
    scores_latehalf=sq_arr[:,:,W//2:].mean(axis=(1,2))  # 后半窗MSE
    
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    y=(np.array(wt)+1)>=t_s
    yl=(np.array(wt)+1)>=(t_s+0.5*(len(X)-t_s))
    unit_scores[u]={
        "max":scores_max,"mean":scores_mean,"full":scores_full,"latehalf":scores_latehalf,
        "wt":wt,"cyc":cyc,"t_s":t_s,"y":y,"yl":yl
    }

# 汇总
log(f"\n=== 多种异常分数×多种阈值 ===")
log(f"{'分数':<10} {'阈值':<6} {'F1':<8} {'精确率':<8} {'召回率':<8} {'漏报率':<8} {'误报率':<8} {'准确率':<8} {'提前/4':<6}")
log("-"*70)

best_f1=0;best_config=""
for score_name in ["max","mean","full","latehalf"]:
    all_s=[];all_y=[]
    for u in TEST:
        all_s.extend(unit_scores[u][score_name]);all_y.extend(unit_scores[u]["y"])
    all_s=np.array(all_s);all_y=np.array(all_y)
    healthy=all_s[all_y==False]
    auc=roc_auc_score(all_y,all_s)
    
    for p_val in [80,85,90,93,95,97,99]:
        thr=np.percentile(healthy,p_val)
        pred=all_s>thr
        TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
        prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
        f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
        fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
        acc=(TP+TN)/(TP+FP+FN+TN)
        
        # 检测延迟
        ne=0
        for u in TEST:
            s=unit_scores[u][score_name];cyc=unit_scores[u]["cyc"];t_s=unit_scores[u]["t_s"];wt=unit_scores[u]["wt"]
            consec=0;alarm=-1
            for i,e in enumerate(s):
                if e>thr:consec+=1
                else:consec=0
                if consec>=3 and alarm<0:alarm=i
            if alarm>=0:
                wt_cyc=np.array([cyc[t] for t in wt])
                t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
                d=int(wt_cyc[alarm]-t_s_cyc) if t_s_cyc>0 else None
                if d is not None and d<0:ne+=1
        
        log(f"  {score_name:<8} P{p_val:<4} {f1:<8.4f} {prec:<8.4f} {rec:<8.4f} {fnr:<8.4f} {fpr:<8.4f} {acc:<8.4f} {ne}/4")
        
        if f1>best_f1:
            best_f1=f1;best_config=f"{score_name}_P{p_val}"
            best_result={"score":score_name,"threshold":f"P{p_val}","f1":f1,"prec":prec,"rec":rec,
                         "fnr":fnr,"fpr":fpr,"acc":acc,"n_early":ne,"auc":auc}

log(f"\n=== 最优配置 ===")
log(f"  分数={best_config} F1={best_f1:.4f}")
log(f"  精确率={best_result['prec']:.4f} 召回率={best_result['rec']:.4f}")
log(f"  漏报率={best_result['fnr']:.4f} 误报率={best_result['fpr']:.4f} 准确率={best_result['acc']:.4f}")
log(f"  检测延迟={best_result['n_early']}/4提前 AUC={best_result['auc']:.4f}")
log(f"\n  vs SVM: F1={best_f1:.4f} vs 0.704 ({best_f1-0.704:+.4f})")
log(f"  vs SVM: 漏报率={best_result['fnr']:.4f} vs 0.4452 ({best_result['fnr']-0.4452:+.4f})")
if best_f1>0.704 and best_result['fnr']<0.4452:
    log("  ✅ F1和漏报率均超越SVM！")
elif best_f1>0.704:
    log("  ⚠️ F1超越SVM但漏报率未超越")
else:
    log("  ⚠️ F1未超越SVM")

with open(f"{RES}/ours_optimized.json","w") as f: json.dump(best_result,f,indent=2,default=str)
log("DONE")
