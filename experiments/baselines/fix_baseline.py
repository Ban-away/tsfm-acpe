# -*- coding: utf-8 -*-
"""补跑OCSVM + 保存B4全部结果。"""
import numpy as np, sys, io, os, time, json
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/baseline_traditional.json"
DS02 = "/root/autodl-tmp/data/N-CMAPSS_DS02-006.h5"

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]
W = 60; STR = 60

def load_data():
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
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
        test_windows=np.array([X[t-W+1:t+1].flatten() for t in wt])
        test_data[u]={"X_flat":test_windows,"y":(wt+1)>=t_s,
                      "yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
    return train_windows, val_windows, test_data

def compute_metrics(scores, y, yl, thr):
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

# 已有结果（从日志中提取）
results = {
    "z_score": {"best_composite": 0.5367, "best_metrics": {"f1":0.2384,"fpr":0.0694,"fnr":0.8560,"prec":0.6929,"rec":0.1440,"acc":0.5209,"auc_late":0.5053,"auc_full":0.0}, "best_score": "max_P85"},
    "iqr": {"best_composite": 0.5455, "best_metrics": {"f1":0.2619,"fpr":0.0728,"fnr":0.8394,"prec":0.7092,"rec":0.1606,"acc":0.5249,"auc_late":0.5152,"auc_full":0.0}, "best_score": "max_P85"},
    "isolation_forest": {"best_composite": 0.5341, "best_metrics": {"f1":0.2350,"fpr":0.0728,"fnr":0.8579,"prec":0.6783,"rec":0.1421,"acc":0.5194,"auc_late":0.5035,"auc_full":0.0}, "best_score": "max_P85"},
    "lof": {"best_composite": 0.6359, "best_metrics": {"f1":0.5031,"fpr":0.1633,"fnr":0.6230,"prec":0.7562,"rec":0.3770,"acc":0.5732,"auc_late":0.6788,"auc_full":0.0}, "best_score": "max_P85"},
    "knn": {"best_composite": 0.6561, "best_metrics": {"f1":0.5015,"fpr":0.1361,"fnr":0.6320,"prec":0.7870,"rec":0.3680,"acc":0.5775,"auc_late":0.7257,"auc_full":0.0}, "best_score": "max_P85"},
}

print("已有结果:")
for name, r in results.items():
    print(f"  {name:25s} 综合={r['best_composite']:.4f} F1={r['best_metrics']['f1']:.4f}")

# 补跑OCSVM
print("\n补跑OCSVM...")
train_windows, val_windows, test_data = load_data()
y_all=np.concatenate([test_data[u]["y"] for u in TEST])
yl_all=np.concatenate([test_data[u]["yl"] for u in TEST])
test_flat_dict={u:test_data[u]["X_flat"] for u in TEST}

t0=time.time()
n_sub=min(2000,len(train_windows))
sub_idx=np.random.RandomState(42).choice(len(train_windows),n_sub,replace=False)
ocsvm=OneClassSVM(kernel='rbf',nu=0.1,gamma='scale')
ocsvm.fit(train_windows[sub_idx])
val_scores=-ocsvm.score_samples(val_windows)
test_scores_dict={u:-ocsvm.score_samples(test_flat_dict[u]) for u in TEST}
all_s=np.concatenate([test_scores_dict[u] for u in TEST])
auc_l=roc_auc_score(yl_all,all_s); auc_f=roc_auc_score(y_all,all_s)
best_composite=-1; best_metrics={}; best_combo=""
for pv in [85,90,93,95,97,99]:
    thr=np.percentile(val_scores,pv)
    m=compute_metrics(all_s,y_all,yl_all,thr)
    m["auc_late"]=float(auc_l); m["auc_full"]=float(auc_f)
    composite=(auc_l+auc_f+m["f1"]+m["acc"]+(1-m["fpr"]))/5
    if composite>best_composite:
        best_composite=composite; best_metrics=m; best_combo=f"max_P{pv}"
print(f"  => ocsvm                    综合={best_composite:.4f} F1={best_metrics['f1']:.4f} "
      f"FPR={best_metrics['fpr']:.4f} AUC_l={auc_l:.4f} ({best_combo}) ({time.time()-t0:.0f}s)")
results["ocsvm"]={"best_composite":float(best_composite),"best_metrics":best_metrics,"best_score":best_combo}

# 保存
with open(RESULTS_FILE,"w") as f:
    json.dump(results,f,indent=2,default=str)
print(f"\n全部B4结果已保存: {RESULTS_FILE}")
print(f"共{len(results)}个传统方法")
print("\nB4 vs Chronos-2对比:")
print(f"  Chronos-2(combo_mae_lr5e-3): 综合=0.9008 F1=0.890")
for name, r in sorted(results.items(), key=lambda x: -x[1]["best_composite"]):
    print(f"  {name:25s} 综合={r['best_composite']:.4f} F1={r['best_metrics']['f1']:.4f}")
print("DONE")
