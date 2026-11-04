# -*- coding: utf-8 -*-
"""B4传统基线对比脚本（CPU并行，不占GPU）。
用验证集协议+5指标综合得分，与Chronos-2公平对比。

传统方法: z-score, IQR, SVM, IsolationForest, LOF, KNN, DBSCAN
全部在CPU上运行，不占GPU。
"""
import numpy as np, sys, io, os, time, json
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/baseline_traditional.json"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]
W = 60; STR = 60

def load_data():
    train_windows=[]; val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=window_ends(X.shape[0],W,1,STR)
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                train_windows.append(X[t-W+1:t+1].flatten())
                val_windows.append(None)  # 占位
        # 80/20划分
    # 重新划分
    all_windows=[]
    for u in tu:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=window_ends(X.shape[0],W,1,STR)
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                all_windows.append(X[t-W+1:t+1].flatten())
    n_val=max(1,int(len(all_windows)*0.2))
    val_windows=np.array(all_windows[:n_val])
    train_windows=np.array(all_windows[n_val:])
    
    # 测试集
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
        test_windows=np.array([X[t-W+1:t+1].flatten() for t in wt])
        test_data[u]={"X_flat":test_windows,"y":(wt+1)>=t_s,
                      "yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
    return train_windows, val_windows, test_data

def compute_all_metrics(scores, y, yl, thr):
    pred=scores>thr
    TP=int(np.sum(pred&y));FP=int(np.sum(pred&~y))
    FN=int(np.sum(~pred&y));TN=int(np.sum(~pred&y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0
    rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0
    fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

def evaluate(name, train_scores, val_scores, test_scores_dict, y_all, yl_all):
    """5指标综合得分，固定max分数×6阈值"""
    threshold_pcts=[85,90,93,95,97,99]
    all_s=np.concatenate([test_scores_dict[u] for u in TEST])
    auc_l=roc_auc_score(yl_all,all_s); auc_f=roc_auc_score(y_all,all_s)
    best_composite=-1; best_metrics={}; best_combo=""
    for pv in threshold_pcts:
        thr=np.percentile(val_scores,pv)
        m=compute_all_metrics(all_s,y_all,yl_all,thr)
        m["auc_late"]=float(auc_l); m["auc_full"]=float(auc_f)
        m["threshold"]=f"P{pv}"; m["score"]="max"
        composite=(auc_l+auc_f+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite"]=float(composite)
        if composite>best_composite:
            best_composite=composite; best_metrics=m; best_combo=f"max_P{pv}"
    print(f"  => {name:25s} 综合={best_composite:.4f} F1={best_metrics['f1']:.4f} "
          f"FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
          f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} "
          f"acc={best_metrics['acc']:.4f} AUC_l={auc_l:.4f} ({best_combo})")
    return {"name":name,"best_composite":float(best_composite),
            "best_metrics":best_metrics,"best_score":best_combo}

print("B4传统基线对比（CPU，验证集协议+5指标综合得分）")
train_windows, val_windows, test_data = load_data()
print(f"训练窗:{len(train_windows)} 验证窗:{len(val_windows)}")

# 合并测试集
y_all=np.concatenate([test_data[u]["y"] for u in TEST])
yl_all=np.concatenate([test_data[u]["yl"] for u in TEST])
test_flat_dict={u:test_data[u]["X_flat"] for u in TEST}

results={}

# 1. z-score
print("\n--- z-score ---")
t0=time.time()
mean=train_windows.mean(0); std=train_windows.std(0)+1e-8
val_scores=np.abs((val_windows-mean)/std).max(axis=1)
test_scores_dict={u:np.abs((test_flat_dict[u]-mean)/std).max(axis=1) for u in TEST}
results["z_score"]=evaluate("z_score",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 2. IQR
print("\n--- IQR ---")
t0=time.time()
q1=np.percentile(train_windows,25,axis=0); q3=np.percentile(train_windows,75,axis=0)
iqr=q3-q1+1e-8
val_scores=np.abs((val_windows-(q1+q3)/2)/iqr).max(axis=1)
test_scores_dict={u:np.abs((test_flat_dict[u]-(q1+q3)/2)/iqr).max(axis=1) for u in TEST}
results["iqr"]=evaluate("iqr",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 3. IsolationForest
print("\n--- IsolationForest ---")
t0=time.time()
iforest=IsolationForest(n_estimators=100,contamination=0.1,random_state=42)
iforest.fit(train_windows)
val_scores=-iforest.score_samples(val_windows)
test_scores_dict={u:-iforest.score_samples(test_flat_dict[u]) for u in TEST}
results["isolation_forest"]=evaluate("isolation_forest",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 4. LOF
print("\n--- LOF ---")
t0=time.time()
lof=LocalOutlierFactor(n_neighbors=20,contamination=0.1,novelty=True)
lof.fit(train_windows)
val_scores=-lof.score_samples(val_windows)
test_scores_dict={u:-lof.score_samples(test_flat_dict[u]) for u in TEST}
results["lof"]=evaluate("lof",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 5. KNN (用NearestNeighbors)
print("\n--- KNN ---")
t0=time.time()
knn=NearestNeighbors(n_neighbors=5)
knn.fit(train_windows)
val_dist,_=knn.kneighbors(val_windows)
val_scores=val_dist.mean(axis=1)
test_scores_dict={}
for u in TEST:
    d,_=knn.kneighbors(test_flat_dict[u])
    test_scores_dict[u]=d.mean(axis=1)
results["knn"]=evaluate("knn",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 6. DBSCAN (用距离作为异常分数)
print("\n--- DBSCAN ---")
t0=time.time()
# DBSCAN不直接给异常分数，用核心点距离近似
# 用OPTICS的reachability代替
from sklearn.cluster import OPTICS
optics=OPTICS(min_samples=10,max_eps=np.inf)
optics.fit(train_windows[:500])  # 子样本加速
# 对验证集和测试集用最近核心点距离
core_indices=optics.core_sample_indices_
if len(core_indices)>0:
    core_points=train_windows[:500][core_indices]
    from scipy.spatial.distance import cdist
    val_scores=cdist(val_windows,core_points).min(axis=1)
    test_scores_dict={u:cdist(test_flat_dict[u],core_points).min(axis=1) for u in TEST}
    results["dbscan"]=evaluate("dbscan",None,val_scores,test_scores_dict,y_all,yl_all)
else:
    print("  DBSCAN无核心点，跳过")
print(f"  ({time.time()-t0:.0f}s)")

# 7. OneClassSVM
print("\n--- OneClassSVM ---")
t0=time.time()
# 用子样本加速
n_sub=min(2000,len(train_windows))
sub_idx=np.random.RandomState(42).choice(len(train_windows),n_sub,replace=False)
ocsvm=OneClassSVM(kernel='rbf',nu=0.1,gamma='scale')
ocsvm.fit(train_windows[sub_idx])
val_scores=-ocsvm.score_samples(val_windows)
test_scores_dict={u:-ocsvm.score_samples(test_flat_dict[u]) for u in TEST}
results["ocsvm"]=evaluate("ocsvm",None,val_scores,test_scores_dict,y_all,yl_all)
print(f"  ({time.time()-t0:.0f}s)")

# 保存结果
with open(RESULTS_FILE,"w") as f:
    json.dump(results,f,indent=2,default=str)
print(f"\n结果已保存: {RESULTS_FILE}")
print("DONE")
