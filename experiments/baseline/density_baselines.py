# -*- coding: utf-8 -*-
"""DBSCAN对比实验 + LOF/KNN补全密度/距离类基线。

与SVM完全公平对比：
- 相同窗口统计特征(mean/std/slope/max/min/range)
- 相同PCA(30)降维
- 相同数据划分
- 相同阈值方法论(训练数据)
- 统一8指标

新增方法:
1. DBSCAN — 密度聚类(eps/min_samples grid search)
2. LOF — 局部异常因子(密度估计)
3. KNN — K近邻距离(距离异常检测)

这三种覆盖密度/距离类异常检测，补全四大类对比。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
import pandas as pd, h5py
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

# === 统一配置(与comprehensive_optimize.py完全一致) ===
W=60; STR=60; BS=64
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

# === 数据加载(与comprehensive_optimize.py一致) ===
all_X_raw=[adapter.load_unit(u)["X"] for u in tu]
ax=np.concatenate(all_X_raw); mx=ax.mean(0); sx=ax.std(0)+1e-6
all_W_raw=[adapter.load_unit(u)["W"] for u in tu]
aw=np.concatenate(all_W_raw); mw=aw.mean(0); sw=aw.std(0)+1e-6

train_windows=[]
for u in tu:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_windows.append((X[t-W+1:t+1]-mx)/sx)
train_windows=np.array(train_windows)
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,cyc=ud["X"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    windows=np.array([(X[t-W+1:t+1]-mx)/sx for t in wt])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":windows,"wt":wt,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(train_windows)}, 通道:{N_CH}")

# === 窗口统计特征(与SVM完全一致) ===
def window_features(windows, types=["mean","std","slope","max","min","range"]):
    N=len(windows);feats=[]
    if "mean" in types:feats.append(windows.mean(axis=1))
    if "std" in types:feats.append(windows.std(axis=1))
    if "slope" in types:
        x=np.arange(W);feats.append(np.array([np.polyfit(x,windows[i],1)[0] for i in range(N)]))
    if "max" in types:feats.append(windows.max(axis=1))
    if "min" in types:feats.append(windows.min(axis=1))
    if "range" in types:feats.append(windows.max(axis=1)-windows.min(axis=1))
    return np.concatenate(feats,axis=1)

train_feat=window_features(train_windows)
pca=PCA(n_components=30);train_feat_pca=pca.fit_transform(train_feat)
log(f"PCA后: {train_feat_pca.shape}")

# 测试特征
all_test_feat_pca={};all_y=[];all_yl=[];unit_info={}
for u in TEST:
    feat=window_features(test_data[u]["windows"])
    all_test_feat_pca[u]=pca.transform(feat)
    all_y.extend(test_data[u]["y"]);all_yl.extend(test_data[u]["yl"])
    unit_info[u]={"wt":test_data[u]["wt"],"cyc":test_data[u]["cyc"],"t_s":test_data[u]["t_s"],
                  "y":test_data[u]["y"],"yl":test_data[u]["yl"]}
all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)

# === 统一评测函数 ===
def evaluate(name, train_scores, test_scores_dict, threshold_type="percentile"):
    """统一8指标评测。threshold_type: percentile=训练分数P95, dbscan=噪声标记"""
    all_s=[]
    for u in TEST:
        all_s.extend(test_scores_dict[u])
    all_s=np.asarray(all_s,dtype=np.float64)
    
    if threshold_type=="percentile":
        thr=np.percentile(train_scores,95)
        pred=all_s>thr
    elif threshold_type=="label":
        # DBSCAN: -1=噪声=异常, 直接用标签
        pred=all_s>0  # 噪声点标记为1
    else:
        thr=np.percentile(train_scores,95)
        pred=all_s>thr
    
    if threshold_type=="label":
        # DBSCAN模式：分数是二分类标签(1=异常,0=正常)，无法算AUC
        # 用decision_function替代：距离最近核心点的距离
        auc_l=0;auc_f=0
    else:
        auc_l=roc_auc_score(all_yl,all_s) if len(np.unique(all_yl))>1 else 0
        auc_f=roc_auc_score(all_y,all_s) if len(np.unique(all_y))>1 else 0
    
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0
    rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0
    fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    
    # 检测延迟
    n_early=0;details=[]
    for u in TEST:
        s=test_scores_dict[u];cyc=unit_info[u]["cyc"];t_s=unit_info[u]["t_s"];wt=unit_info[u]["wt"]
        if threshold_type=="label":
            alarm_s=s>0
        else:
            thr_u=np.percentile(train_scores,95)
            alarm_s=s>thr_u
        consec=0;alarm=-1
        for i,e in enumerate(alarm_s):
            if e:consec+=1
            else:consec=0
            if consec>=3 and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else t_s
            d=int(wt_cyc[alarm]-t_s_cyc)
            if d<0:n_early+=1
            details.append({"unit":u,"delay":d,"early":d<0})
        else:
            details.append({"unit":u,"delay":None,"early":False})
    
    r={"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),"prec":float(prec),
       "rec":float(rec),"fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),
       "n_early":n_early,"n_units":len(details),"unit_details":details}
    log(f"  {name:<20} AUC={auc_l:.4f} F1={f1:.4f} FPR={fpr:.4f} FNR={fnr:.4f} acc={acc:.4f} 提前={n_early}/{len(details)}")
    return r

# ============================================================
# 1. DBSCAN (密度聚类)
# ============================================================
log("\n=== DBSCAN ===")
# Grid search on eps/min_samples
best_dbscan=None;best_f1=0;best_config=""
for eps in [0.5,1.0,2.0,3.0,5.0]:
    for ms in [5,10,20,50]:
        db=DBSCAN(eps=eps,min_samples=ms,n_jobs=-1)
        labels=db.fit_predict(train_feat_pca)
        n_noise=np.sum(labels==-1)
        n_clusters=len(set(labels))-(1 if -1 in labels else 0)
        if n_clusters<1 or n_noise>len(train_feat_pca)*0.5:
            continue
        # 训练分数：到最近核心点的距离（越大越异常）
        core_mask=labels!=-1
        if np.sum(core_mask)<10:
            continue
        core_points=train_feat_pca[core_mask]
        nn=NearestNeighbors(n_neighbors=1).fit(core_points)
        train_dist,_=nn.kneighbors(train_feat_pca)
        train_scores_dbscan=train_dist.flatten()
        # 测试分数
        test_scores_dbscan={}
        for u in TEST:
            test_dist,_=nn.kneighbors(all_test_feat_pca[u])
            test_scores_dbscan[u]=test_dist.flatten()
        # 评测
        r=evaluate(f"DBSCAN(eps={eps},ms={ms})",train_scores_dbscan,test_scores_dbscan)
        if r["f1"]>best_f1:
            best_f1=r["f1"];best_dbscan=r;best_config=f"eps={eps},min_samples={ms}"
log(f"  DBSCAN最优: {best_config} F1={best_f1:.4f}")

# ============================================================
# 2. LOF (局部异常因子)
# ============================================================
log("\n=== LOF ===")
best_lof=None;best_f1_lof=0;best_config_lof=""
for n_neighbors in [5,10,20,50,100]:
    lof=LocalOutlierFactor(n_neighbors=n_neighbors,novelty=True)
    lof.fit(train_feat_pca)
    train_scores_lof=-lof.score_samples(train_feat_pca)  # 越大越异常
    test_scores_lof={}
    for u in TEST:
        test_scores_lof[u]=-lof.score_samples(all_test_feat_pca[u])
    r=evaluate(f"LOF(k={n_neighbors})",train_scores_lof,test_scores_lof)
    if r["f1"]>best_f1_lof:
        best_f1_lof=r["f1"];best_lof=r;best_config_lof=f"k={n_neighbors}"
log(f"  LOF最优: {best_config_lof} F1={best_f1_lof:.4f}")

# ============================================================
# 3. KNN距离异常检测
# ============================================================
log("\n=== KNN ===")
best_knn=None;best_f1_knn=0;best_config_knn=""
for k in [1,3,5,10,20]:
    nn=NearestNeighbors(n_neighbors=k).fit(train_feat_pca)
    train_dist,_=nn.kneighbors(train_feat_pca)
    train_scores_knn=train_dist.mean(axis=1)  # 平均距离
    test_scores_knn={}
    for u in TEST:
        test_dist,_=nn.kneighbors(all_test_feat_pca[u])
        test_scores_knn[u]=test_dist.mean(axis=1)
    r=evaluate(f"KNN(k={k})",train_scores_knn,test_scores_knn)
    if r["f1"]>best_f1_knn:
        best_f1_knn=r["f1"];best_knn=r;best_config_knn=f"k={k}"
log(f"  KNN最优: {best_config_knn} F1={best_f1_knn:.4f}")

# ============================================================
# 4. SVM(重跑作为参照，与comprehensive_optimize.py一致)
# ============================================================
log("\n=== SVM(参照) ===")
svm=OneClassSVM(kernel='linear',nu=0.05,gamma='scale')
svm.fit(train_feat_pca)
train_scores_svm=-svm.decision_function(train_feat_pca)
test_scores_svm={}
for u in TEST:
    test_scores_svm[u]=-svm.decision_function(all_test_feat_pca[u])
r_svm=evaluate("SVM",train_scores_svm,test_scores_svm)

# ============================================================
# 5. IsolationForest(重跑参照)
# ============================================================
log("\n=== IsolationForest(参照) ===")
iforest=IsolationForest(n_estimators=500,contamination=0.01,random_state=42)
iforest.fit(train_feat_pca)
train_scores_if=-iforest.score_samples(train_feat_pca)
test_scores_if={}
for u in TEST:
    test_scores_if[u]=-iforest.score_samples(all_test_feat_pca[u])
r_if=evaluate("IF",train_scores_if,test_scores_if)

# ============================================================
# 汇总
# ============================================================
log(f"\n{'='*70}")
log(f"=== 密度/距离类方法对比汇总 ===")
log(f"{'='*70}")
log(f"{'方法':<20} {'类别':<10} {'AUC(late)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*70)
all_methods=[
    ("DBSCAN(最优)","密度聚类",best_dbscan),
    ("LOF(最优)","密度估计",best_lof),
    ("KNN(最优)","距离",best_knn),
    ("SVM(参照)","一分类",r_svm),
    ("IF(参照)","隔离",r_if),
]
for name,cat,r in all_methods:
    if r:
        log(f"  {name:<20} {cat:<10} {r['auc_late']:<10.4f} {r['f1']:<8.4f} {r['fpr']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f} {r['n_early']}/{r['n_units']}")

# 本方案参照(comprehensive_optimize.py结果)
log(f"  {'本方案(参照)':<20} {'重构DL':<10} {'0.986':<10} {'0.878':<8} {'0.115':<8} {'0.180':<8} {'0.839':<8} 4/4")

# 保存
results={"DBSCAN":best_dbscan,"DBSCAN_config":best_config,
         "LOF":best_lof,"LOF_config":best_config_lof,
         "KNN":best_knn,"KNN_config":best_config_knn,
         "SVM":r_svm,"IF":r_if}
with open(f"{RES}/density_distance_baselines.json","w") as f:
    json.dump(results,f,indent=2,default=str)
log(f"\n保存: {RES}/density_distance_baselines.json")
log("DONE")
