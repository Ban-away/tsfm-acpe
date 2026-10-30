# -*- coding: utf-8 -*-
"""完整检测指标：AUC + Precision/Recall/F1 + FPR/FNR + FPR@TPR=95% + 检测延迟。

用最优配置（W=60, lr=0.002, epochs=150）训练 iTrans-VAE+FiLM。
多阈值（P95/P99/P99.5/P99.9）下的完整指标。
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
from sklearn.metrics import roc_auc_score, precision_recall_curve, roc_curve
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

# 最优配置
W=60;STR=30;EP=150;BS=64;LA=64;BE=0.001;DR=0.2;WD=0.001;LR=0.002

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
log(f"训练 iTrans-VAE+FiLM（最优配置: W={W}, lr={LR}, ep={EP}）...")
for ep in range(EP):
    p=np.random.permutation(len(tt));m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS];bx=torch.stack([tt[i][0] for i in idx]).cuda();bw=torch.stack([tt[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw);r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean();loss=r+BE*kl;o.zero_grad();loss.backward();o.step()
    sch.step()
    if(ep+1)%50==0:log(f"  Ep {ep+1}: {loss.item():.4f}")

m.eval()
# 计算所有测试窗口的误差和标签
all_errors=[];all_y=[];all_yl=[];all_wt=[];all_cyc=[]
per_unit={}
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
    all_errors.extend(am);all_y.extend(y);all_yl.extend(yl);all_wt.extend(wt)
    per_unit[u]={"errors":am,"y":y,"yl":yl,"wt":wt,"cyc":cyc,"t_s":t_s}

all_errors=np.array(all_errors);all_y=np.array(all_y);all_yl=np.array(all_yl)

# === 1. AUC ===
auc_full=roc_auc_score(all_y,all_errors)
auc_late=roc_auc_score(all_yl,all_errors)
log(f"\n=== 1. AUC ===")
log(f"  full AUC: {auc_full:.4f}")
log(f"  late AUC: {auc_late:.4f}")

# === 2. FPR@TPR=95% ===
fpr,tpr,thresholds=roc_curve(all_y,all_errors)
idx_95=np.argmin(np.abs(tpr-0.95))
fpr_at_95=fpr[idx_95]
log(f"\n=== 2. FPR@TPR=95% ===")
log(f"  FPR@TPR=95%: {fpr_at_95:.4f} (即检出95%退化时，误报率={fpr_at_95:.1%})")

# === 3. 多阈值下的 Precision/Recall/F1/FPR/FNR ===
log(f"\n=== 3. 多阈值指标 ===")
# 健康段误差分布（用于定阈值）
healthy_errors=all_errors[all_y==False]
log(f"  健康段误差: mean={healthy_errors.mean():.6f}, std={healthy_errors.std():.6f}")
log(f"  退化段误差: mean={all_errors[all_y==True].mean():.6f}, std={all_errors[all_y==True].std():.6f}")

log(f"\n{'阈值':<12} {'Precision':<12} {'Recall':<10} {'F1':<10} {'FPR':<10} {'FNR':<10} {'Accuracy':<10}")
log("-"*76)

threshold_results={}
for p_name, p_val in [("P95",np.percentile(healthy_errors,95)),
                       ("P99",np.percentile(healthy_errors,99)),
                       ("P99.5",np.percentile(healthy_errors,99.5)),
                       ("P99.9",np.percentile(healthy_errors,99.9)),
                       ("mean+2σ",healthy_errors.mean()+2*healthy_errors.std()),
                       ("mean+3σ",healthy_errors.mean()+3*healthy_errors.std())]:
    pred=all_errors>p_val
    TP=np.sum(pred&(all_y==True))
    FP=np.sum(pred&(all_y==False))
    FN=np.sum(~pred&(all_y==True))
    TN=np.sum(~pred&(all_y==False))
    precision=TP/(TP+FP) if (TP+FP)>0 else 0
    recall=TP/(TP+FN) if (TP+FN)>0 else 0
    f1=2*precision*recall/(precision+recall) if (precision+recall)>0 else 0
    fpr_val=FP/(FP+TN) if (FP+TN)>0 else 0
    fnr_val=FN/(FN+TP) if (FN+TP)>0 else 0
    accuracy=(TP+TN)/(TP+FP+FN+TN)
    log(f"  {p_name:<10} {precision:<12.4f} {recall:<10.4f} {f1:<10.4f} {fpr_val:<10.4f} {fnr_val:<10.4f} {accuracy:<10.4f}")
    threshold_results[p_name]={"precision":precision,"recall":recall,"f1":f1,"fpr":fpr_val,"fnr":fnr_val,"accuracy":accuracy,
                                "TP":int(TP),"FP":int(FP),"FN":int(FN),"TN":int(TN),"threshold":float(p_val)}

# === 4. 检测延迟（P99阈值，k=3）===
log(f"\n=== 4. 检测延迟（P99, k=3）===")
p99=np.percentile(healthy_errors,99)
k=3
for u in TEST:
    pu=per_unit[u];errors=pu["errors"];y=pu["y"];cyc=pu["cyc"];t_s=pu["t_s"]
    consecutive=0;alarm_idx=-1
    for i,e in enumerate(errors):
        if e>p99:
            consecutive+=1
            if consecutive>=k and alarm_idx<0:alarm_idx=i
        else:consecutive=0
    if alarm_idx>=0:
        wt=pu["wt"];alarm_cyc=int(cyc[wt[alarm_idx]])
        t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
        delay=alarm_cyc-t_s_cyc if t_s_cyc>0 else None
        status=f"提前{-delay}周期" if delay and delay<0 else f"延迟{delay}周期" if delay else "未告警"
        log(f"  u{u}: t_s={t_s_cyc}周期, 告警={alarm_cyc}周期, {status}")
    else:
        log(f"  u{u}: 未告警")

# === 5. 最优阈值（F1最大）===
log(f"\n=== 5. 最优阈值（F1最大）===")
best_f1=0;best_thr=""
for name,r in threshold_results.items():
    if r["f1"]>best_f1:best_f1=r["f1"];best_thr=name
log(f"  最优阈值: {best_thr} (F1={best_f1:.4f})")
log(f"  Precision={threshold_results[best_thr]['precision']:.4f} (1-Precision=误报率={1-threshold_results[best_thr]['precision']:.4f})")
log(f"  Recall={threshold_results[best_thr]['recall']:.4f} (1-Recall=漏报率={1-threshold_results[best_thr]['recall']:.4f})")
log(f"  Accuracy={threshold_results[best_thr]['accuracy']:.4f}")

# 保存
with open(f"{RES}/detection_metrics_full.json","w") as f:
    json.dump({"auc_full":auc_full,"auc_late":auc_late,"fpr_at_tpr95":fpr_at_95,
               "thresholds":threshold_results,"best_threshold":best_thr,
               "config":{"W":W,"lr":LR,"epochs":EP}},f,indent=2,default=str)
log(f"\n保存: detection_metrics_full.json")
log("DONE")
