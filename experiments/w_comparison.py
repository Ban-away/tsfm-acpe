# -*- coding: utf-8 -*-
"""最小验证：对比W=60/75/90的完整检测指标，找AUC+漏报率+检测延迟的最优平衡。

每个W计算：AUC + Precision/Recall/F1 + FPR/FNR + 检测延迟
统一超参：lr=0.002, ep=150, dropout=0.2, wd=0.001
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
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
EP=150;BS=64;LA=64;BE=0.001;DR=0.2;WD=0.001;LR=0.002

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=4):
        super().__init__();s.nc=nc;s.dm=dm;s.uf=uf
        s.ve=nn.Linear(win,dm);s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl);ed=nc*dm
        s.mu=nn.Linear(ed,la);s.lv=nn.Linear(ed,la)
        if uf:s.fi=nn.Linear(cd,la*2)
        s.fl=nn.Linear(la,ed);s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        B=x.shape[0];h=s.ve(x)+s.pe;h=s.enc(h).reshape(B,-1)
        mu=s.mu(h);lv=s.lv(h);z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if s.uf and c is not None:g,b=s.fi(c).chunk(2,-1);z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

def run_config(W, STR):
    """训练+评测完整指标"""
    # 数据
    all_X=[];all_W=[];td=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"];all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3: td.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
    tt=[]
    for xw,ww in td:
        xn=(xw-mx)/sx;wn=(ww-mw)/sw
        tt.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
    
    # 训练
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    m=iVAE(N_CH,W,dr=DR,la=LA,uf=True,cd=4).cuda()
    o=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
    for ep in range(EP):
        p=np.random.permutation(len(tt));m.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS];bx=torch.stack([tt[i][0] for i in idx]).cuda();bw=torch.stack([tt[i][1] for i in idx]).cuda()
            xh,mu,lv=m(bx,bw);r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean();loss=r+BE*kl;o.zero_grad();loss.backward();o.step()
        sch.step()
    m.eval()
    
    # 评测
    all_errors=[];all_y=[];all_yl=[]
    delays={}
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        am=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=m(ctx,con);sq=(ctx-xh)**2;am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.nan_to_num(np.array(am[:len(wt)]))
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        y=(wt+1)>=t_s;yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
        all_errors.extend(am);all_y.extend(y);all_yl.extend(yl)
        
        # 检测延迟
        healthy=am[y==False]
        p99=np.percentile(healthy,99) if len(healthy)>10 else am.mean()
        k=3;consec=0;alarm=-1
        for i,e in enumerate(am):
            if e>p99:consec+=1
            elif consec>=k and alarm<0:alarm=i;consec=0
            else:consec=0
            if consec>=k and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
            d=int(wt_cyc[alarm]-t_s_cyc) if t_s_cyc>0 else None
            delays[u]=d
        else:delays[u]=None
    
    all_errors=np.array(all_errors);all_y=np.array(all_y);all_yl=np.array(all_yl)
    
    # AUC
    auc_full=roc_auc_score(all_y,all_errors)
    auc_late=roc_auc_score(all_yl,all_errors)
    
    # 多阈值
    healthy_err=all_errors[all_y==False]
    metrics={}
    for pn,pv in [("P95",np.percentile(healthy_err,95)),("P99",np.percentile(healthy_err,99)),
                   ("m+2s",healthy_err.mean()+2*healthy_err.std()),("m+3s",healthy_err.mean()+3*healthy_err.std())]:
        pred=all_errors>pv
        TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
        prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
        f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
        fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
        acc=(TP+TN)/(TP+FP+FN+TN)
        metrics[pn]={"prec":prec,"rec":rec,"f1":f1,"fpr":fpr,"fnr":fnr,"acc":acc}
    
    del m;torch.cuda.empty_cache()
    return {"auc_full":auc_full,"auc_late":auc_late,"metrics":metrics,"delays":delays}

# === 对比 W=60/75/90 ===
log("=== W对比：完整检测指标 ===")
log(f"统一超参: lr={LR}, ep={EP}, dropout={DR}, wd={WD}")
log(f"\n{'W':<6} {'AUC_late':<10} {'P95_F1':<8} {'P95_漏报':<10} {'P95_误报':<10} {'P99_F1':<8} {'P99_漏报':<10} {'延迟(提前/4)':<12}")
log("-"*76)

results={}
for W,STR in [(60,30),(75,37),(90,45),(90,60)]:
    r=run_config(W,STR)
    results[f"W{W}_S{STR}"]=r
    m95=r["metrics"]["P95"];m99=r["metrics"]["P99"]
    n_early=sum(1 for d in r["delays"].values() if d is not None and d<0)
    log(f"  {W:<4} {r['auc_late']:<10.4f} {m95['f1']:<8.4f} {m95['fnr']:<10.4f} {m95['fpr']:<10.4f} {m99['f1']:<8.4f} {m99['fnr']:<10.4f} {n_early}/4{'(S='+str(STR)+')':<8}")
    # 逐机组延迟
    for u in TEST:
        d=r["delays"].get(u)
        s=f"提前{-d}" if d is not None and d<0 else f"延迟{d}" if d is not None else "未告警"
        log(f"    u{u}: {s}")

# === 找最优配置 ===
log(f"\n=== 最优配置选择 ===")
best_key="";best_score=-1
for key,r in results.items():
    m95=r["metrics"]["P95"]
    n_early=sum(1 for d in r["delays"].values() if d is not None and d<0)
    # 综合评分：AUC + F1 + 检测延迟 + 低漏报
    score=r["auc_late"]*0.3+m95["f1"]*0.3+n_early/4*0.2+(1-m95["fnr"])*0.2
    if score>best_score:best_score=score;best_key=key
    log(f"  {key}: AUC={r['auc_late']:.4f} F1={m95['f1']:.4f} 漏报={m95['fnr']:.4f} 提前={n_early}/4 评分={score:.4f}")

log(f"\n最优配置: {best_key} (评分={best_score:.4f})")
br=results[best_key]
log(f"  AUC(late)={br['auc_late']:.4f}")
log(f"  P95: F1={br['metrics']['P95']['f1']:.4f} 精确率={br['metrics']['P95']['prec']:.4f} 召回率={br['metrics']['P95']['rec']:.4f} 误报率={br['metrics']['P95']['fpr']:.4f} 漏报率={br['metrics']['P95']['fnr']:.4f} 准确率={br['metrics']['P95']['acc']:.4f}")
log(f"  检测延迟:")
for u in TEST:
    d=br["delays"].get(u)
    s=f"提前{-d}周期" if d is not None and d<0 else f"延迟{d}周期" if d is not None else "未告警"
    log(f"    u{u}: {s}")

with open(f"{RES}/w_comparison_full_metrics.json","w") as f:
    json.dump(results,f,indent=2,default=str)
log("DONE")
