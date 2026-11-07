# -*- coding: utf-8 -*-
"""SVM完整检测指标：AUC + P/R/F1/FPR/FNR + 检测延迟。

用SVM最优配置(stats_ext/linear/nu=0.05)，计算完整指标。
与本方案(EP=50, P90)公平对比。
"""
import numpy as np,sys,io,os,json
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/code/src")
def log(m): print(m,flush=True)
RES="/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/code/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
W=90;STR=60  # 与本方案一致

# 数据
all_X=[];tw=[]
for u in tu:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"];all_X.append(X)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: tw.append(X[t-W+1:t+1])
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
train_norm=np.array([(w-mx)/sx for w in tw])

# 窗口统计特征（SVM最优配置：stats_ext）
def window_features(windows):
    N=len(windows)
    means=windows.mean(axis=1);stds=windows.std(axis=1)
    x=np.arange(W)
    slopes=np.array([np.polyfit(x, windows[i], 1)[0] for i in range(N)])
    mxs=windows.max(axis=1);mns=windows.min(axis=1);rngs=mxs-mns
    return np.concatenate([means,stds,slopes,mxs,mns,rngs],axis=1)

train_feat=window_features(train_norm)
log(f"训练特征: {train_feat.shape}")

# SVM最优配置
svm=OneClassSVM(kernel='linear',nu=0.05,gamma='scale')
svm.fit(train_feat)
log("SVM训练完成")

# 测试
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    feat=window_features(windows)
    scores=-svm.decision_function(feat)  # 负=异常
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    y=(wt+1)>=t_s;yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
    test_data[u]={"scores":scores,"y":y,"yl":yl,"wt":wt,"cyc":cyc,"t_s":t_s}

# 汇总
all_scores=[];all_y=[]
for u in TEST:
    all_scores.extend(test_data[u]["scores"])
    all_y.extend(test_data[u]["y"])
all_scores=np.array(all_scores);all_y=np.array(all_y)

# AUC
auc=roc_auc_score(all_y,all_scores)
log(f"\nSVM AUC: {auc:.4f}")

# 健康段分数
healthy=all_scores[all_y==False]
log(f"健康段分数: mean={healthy.mean():.4f} std={healthy.std():.4f}")
log(f"退化段分数: mean={all_scores[all_y==True].mean():.4f} std={all_scores[all_y==True].std():.4f}")

# 多阈值 P/R/F1/FPR/FNR
log(f"\n=== SVM完整指标（多阈值）===")
log(f"{'阈值':<10} {'精确率':<10} {'召回率':<10} {'F1':<8} {'误报率':<10} {'漏报率':<10} {'准确率':<10}")
log("-"*68)
for pn,pv in [("P90",np.percentile(healthy,90)),("P95",np.percentile(healthy,95)),
               ("P97",np.percentile(healthy,97)),("P99",np.percentile(healthy,99))]:
    pred=all_scores>pv
    TP=np.sum(pred&all_y);FP=np.sum(pred&~all_y);FN=np.sum(~pred&all_y);TN=np.sum(~pred&~all_y)
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/(TP+FP+FN+TN)
    log(f"  {pn:<8} {prec:<10.4f} {rec:<10.4f} {f1:<8.4f} {fpr:<10.4f} {fnr:<10.4f} {acc:<10.4f}")

# 检测延迟
log(f"\n=== SVM检测延迟（P90/P95 × k=1/2/3）===")
for pn in ["P90","P95"]:
    pv=np.percentile(healthy,int(pn[1:]))
    for k in [1,2,3]:
        n_early=0;details=[]
        for u in TEST:
            td=test_data[u];scores=td["scores"];cyc=td["cyc"];t_s=td["t_s"];wt=td["wt"]
            consec=0;alarm=-1
            for i,s in enumerate(scores):
                if s>pv:consec+=1
                else:consec=0
                if consec>=k and alarm<0:alarm=i
            if alarm>=0:
                wt_cyc=np.array([cyc[t] for t in wt])
                t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else -1
                d=int(wt_cyc[alarm]-t_s_cyc) if t_s_cyc>0 else None
                if d is not None and d<0:n_early+=1
                details.append(f"{'提前'+str(-d) if d and d<0 else '延迟'+str(d) if d else '?'}")
            else:details.append("未告警")
        log(f"  SVM {pn} k={k}: {n_early}/4提前 ({', '.join(details)})")

# 对比本方案
log(f"\n=== 本方案 vs SVM 对比 ===")
log(f"{'指标':<15} {'本方案(P90)':<15} {'SVM(P90)':<15} {'差距':<10}")
log("-"*55)
log(f"  {'AUC':<13} 0.876{'':<10} {auc:<15.4f} {0.876-auc:<+10.4f}")
log(f"  {'F1(P90)':<13} 0.821{'':<10} {'见上':<15}")
log(f"  {'检测延迟':<13} 4/4提前{'':<8} {'见上':<15}")
log("DONE")
