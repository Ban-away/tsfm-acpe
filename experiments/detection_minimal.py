# -*- coding: utf-8 -*-
"""最小改进验证：W=60 + 多阈值(P90-P99) × 多k(1-3) 的检测延迟 + 完整指标。

目标：找到漏报率<15% + 检测延迟≥3/4提前 的配置。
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
W=60;STR=30;EP=50;BS=64;LA=64;BE=0.001;DR=0.2;WD=0.001;LR=0.002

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

torch.manual_seed(42);np.random.seed(42);random.seed(42)
m=iVAE(N_CH,W,dr=DR,la=LA,uf=True,cd=4).cuda()
o=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
log(f"训练 W={W}, EP={EP}, LR={LR}...")
for ep in range(EP):
    p=np.random.permutation(len(tt));m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS];bx=torch.stack([tt[i][0] for i in idx]).cuda();bw=torch.stack([tt[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw);r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean();loss=r+BE*kl;o.zero_grad();loss.backward();o.step()
    sch.step()
m.eval()

# 计算所有测试窗口误差
all_errors=[];all_y=[]
unit_data={}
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
    y=(wt+1)>=t_s
    all_errors.extend(am);all_y.extend(y)
    unit_data[u]={"errors":am,"y":y,"wt":wt,"cyc":cyc,"t_s":t_s}
all_errors=np.array(all_errors);all_y=np.array(all_y)

# 健康段误差
healthy=all_errors[all_y==False]
log(f"\n健康段: mean={healthy.mean():.6f} std={healthy.std():.6f}")
log(f"退化段: mean={all_errors[all_y==True].mean():.6f} std={all_errors[all_y==True].std():.6f}")

# === 1. AUC ===
auc=roc_auc_score(all_y,all_errors)
log(f"\nAUC: {auc:.4f}")

# === 2. 多阈值 P/R/F1/FPR/FNR ===
log(f"\n=== 完整指标（多阈值）===")
log(f"{'阈值':<10} {'精确率':<10} {'召回率':<10} {'F1':<8} {'误报率':<10} {'漏报率':<10} {'准确率':<10}")
log("-"*68)
thresholds={}
for pn,pv in [("P90",np.percentile(healthy,90)),("P95",np.percentile(healthy,95)),
               ("P97",np.percentile(healthy,97)),("P99",np.percentile(healthy,99)),
               ("P99.5",np.percentile(healthy,99.5))]:
    pred=all_errors>pv
    TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/(TP+FP+FN+TN)
    thresholds[pn]={"thr":pv,"prec":prec,"rec":rec,"f1":f1,"fpr":fpr,"fnr":fnr,"acc":acc}
    log(f"  {pn:<8} {prec:<10.4f} {rec:<10.4f} {f1:<8.4f} {fpr:<10.4f} {fnr:<10.4f} {acc:<10.4f}")

# === 3. 检测延迟（多阈值 × 多k）===
log(f"\n=== 检测延迟（多阈值 × 多k）===")
log(f"{'阈值/k':<12} {'k=1':<15} {'k=2':<15} {'k=3':<15}")
log("-"*57)
delay_results={}
for pn in ["P90","P95","P97","P99"]:
    pv=thresholds[pn]["thr"]
    row=f"  {pn:<10}"
    for k in [1,2,3]:
        n_early=0;details=[]
        for u in TEST:
            ud=unit_data[u];errors=ud["errors"];cyc=ud["cyc"];t_s=ud["t_s"];wt=ud["wt"]
            consec=0;alarm=-1
            for i,e in enumerate(errors):
                if e>pv:consec+=1
                else:consec=0
                if consec>=k and alarm<0:alarm=i
            if alarm>=0:
                wt_cyc=np.array([cyc[t] for t in wt])
                t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
                d=int(wt_cyc[alarm]-t_s_cyc) if t_s_cyc>0 else None
                if d is not None and d<0:n_early+=1
                details.append(f"{'提前'+str(-d) if d and d<0 else '延迟'+str(d) if d else '?'}")
            else:details.append("未告警")
        row+=f" {n_early}/4提前({''.join(details[:2])})".ljust(13)
        delay_results[f"{pn}_k{k}"]={"n_early":n_early,"details":details}
    log(row)

# === 4. 最优配置 ===
log(f"\n=== 最优配置（F1 + 检测延迟）===")
# 找 F1>0.8 且检测延迟最好的
best=None
for pn in ["P90","P95","P97","P99"]:
    for k in [1,2,3]:
        f1=thresholds[pn]["f1"]
        ne=delay_results[f"{pn}_k{k}"]["n_early"]
        if f1>0.7 and ne>=2:
            score=f1*0.4+ne/4*0.4+(1-thresholds[pn]["fnr"])*0.2
            if best is None or score>best[2]:
                best=(pn,k,score)
if best:
    pn,k,score=best
    t=thresholds[pn]
    log(f"  阈值={pn} k={k} 评分={score:.4f}")
    log(f"  精确率={t['prec']:.4f} 召回率={t['rec']:.4f} F1={t['f1']:.4f}")
    log(f"  误报率={t['fpr']:.4f} 漏报率={t['fnr']:.4f} 准确率={t['acc']:.4f}")
    log(f"  检测延迟: {delay_results[f'{pn}_k{k}']['n_early']}/4提前")
    for u in TEST:
        d=delay_results[f"{pn}_k{k}"]["details"][TEST.index(u)]
        log(f"    u{u}: {d}")
else:
    log("  未找到 F1>0.7 且 ≥2/4提前的配置")

with open(f"{RES}/detection_metrics_minimal.json","w") as f:
    json.dump({"auc":auc,"thresholds":thresholds,"delays":delay_results,"best":best},f,indent=2,default=str)
log("\nDONE")
