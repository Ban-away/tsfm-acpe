# -*- coding: utf-8 -*-
"""E1重做: 清洗增益评测（修复A/B臂16位小数相同的接线缺陷）
- 检测器: CNN-AE(5854参数, 快速可复训)
- 清洗: 逐传感器作用于训练数据, 带数据变化断言(修复接线缺陷)
- 协议: DS02发动机不相交, W=60, 固定P99验证分位, 2种子"""
import torch, torch.nn as nn, numpy as np, json, time, h5py, pandas as pd, sys, io
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W=60; STR=60; EP=100; BS=64; LR=1e-3
TEST_UNITS=[11,14,15,20]; TRAIN_UNITS=[2,5,10,16,18]

with h5py.File(H5,"r") as f:
    A=f["A_dev"][:]; X_s=f["X_s_dev"][:]
df = pd.DataFrame({"unit":A[:,0].astype(int)})
for i in range(14): df[f"s{i}"]=X_s[:,i]
df["label"]=0
for u in df["unit"].unique():
    idx=np.where(df["unit"]==u)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):],df.columns.get_loc("label")]=1
sensor_cols=[f"s{i}" for i in range(14)]

def make_windows(units):
    ws,ls=[],[]
    for u in units:
        ud=df[df["unit"]==u].reset_index(drop=True)
        X=ud[sensor_cols].values.astype(np.float32); y=ud["label"].values
        for t in range(W-1,len(X),STR):
            if t+1<len(ud) and ud["cycle"][t+1]<3 if "cycle" in ud else False: continue
            ws.append(X[t-W+1:t+1]); ls.append(1 if y[t-W+1:t+1].sum()>W//2 else 0)
    return np.array(ws),np.array(labels:=ls)

def clean_per_sensor(X, stats, mode):
    """逐传感器清洗: X=(n, W, 14)仅作用训练数据"""
    Xc = X.copy()
    changes = []
    for s in range(14):
        col = Xc[:,:,s]
        mu, sd = stats[s,0], stats[s,1]
        if mode == "sigma3":
            lo, hi = mu-3*sd, mu+3*sd
            clipped = np.clip(col, lo, hi)
        elif mode == "quantile":
            lo, hi = np.percentile(col, 1), np.percentile(col, 99)
            clipped = np.clip(col, lo, hi)
        else:
            clipped = col
        delta = float(np.abs(clipped-col).mean())
        changes.append(round(delta,6))
        Xc[:,:,s] = clipped
    return Xc, changes

class CNN_AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv1d(14,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,16,3,padding=1),nn.ReLU())
        self.dec=nn.Sequential(nn.Conv1d(16,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,14,3,padding=1))
    def forward(self,x):
        return self.dec(self.enc(x.permute(0,2,1))).permute(0,2,1)

X_train,y_train=make_windows(TRAIN_UNITS)
X_test,y_test=make_windows(TEST_UNITS)
X_norm=X_train[y_train==0]
n_val=int(len(X_norm)*0.15)
X_val=X_norm[-n_val:]; X_trn=X_norm[:-n_val]
mx=X_trn.mean(axis=(0,1)); sx=X_trn.std(axis=(0,1))+1e-8
stats=np.stack([mx,sx],axis=1)  # (14,2) 逐传感器统计

results={}
for seed in [42,123]:
    for mode in ["raw","sigma3","quantile"]:
        torch.manual_seed(seed); np.random.seed(seed)
        # 清洗仅作用训练数据(测试数据保持原始——评测清洗对模型训练的增益)
        X_trn_c, changes = clean_per_sensor(X_trn, stats, mode)
        assert_msg = f"s{seed}/{mode}: data_change={'YES' if sum(changes)>0 else 'NO'}"
        log(assert_msg)
        if mode!="raw" and sum(changes)==0:
            log("  ERROR: 清洗未改变数据(接线缺陷复发)!"); sys.exit(1)
        X_train_t=torch.tensor((X_trn_c-mx)/sx,dtype=torch.float32)
        X_val_t=torch.tensor((X_val-mx)/sx,dtype=torch.float32)
        X_test_t=torch.tensor((X_test-mx)/sx,dtype=torch.float32)
        model=CNN_AE().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-3)
        for ep in range(EP):
            perm=np.random.permutation(len(X_train_t)); model.train()
            for bi in range(0,len(perm),BS):
                xb=X_train_t[perm[bi:bi+BS]].cuda()
                xh=model(xb); loss=nn.functional.l1_loss(xh,xb)
                opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        def score_set(T):
            out=[]
            with torch.no_grad():
                for i in range(0,len(T),256):
                    xb=T[i:i+256].cuda(); xh=model(xb)
                    out+=list(((xb-xh)**2).mean(dim=(1,2)).cpu().numpy())
            return np.array(out)
        vs=score_set(X_val_t); scores=score_set(X_test_t)
        pr=average_precision_score(y_test,scores); auc=roc_auc_score(y_test,scores)
        thr=np.percentile(vs,99)
        pred=(scores>thr).astype(int)
        f1=f1_score(y_test,pred,zero_division=0); prec=precision_score(y_test,pred,zero_division=0)
        fpr=float(np.mean(scores[y_test==0]>thr)) if (y_test==0).sum()>0 else 0
        score=(f1+pr+auc+prec+(1-fpr))/5
        key=f"{mode}_s{seed}"
        results[key]={"f1":round(float(f1),4),"pr_auc":round(float(pr),4),"auc":round(float(auc),4),
                       "precision":round(float(prec),4),"fpr":round(fpr,4),"unified":round(float(score),4),
                       "cleaning_delta":changes}
        log(f"  {key}: F1={f1:.4f} AUC={auc:.4f} SCORE={score:.4f}")

out={"experiment":"A4: E1 cleaning evaluation redo (wiring-defect fixed)",
     "protocol":"DS02 engine-disjoint, W=60, CNN-AE(5854 params) EP100, cleaning on TRAIN only per-sensor, fixed P99 val, 2 seeds",
     "wiring_check":"每臂断言清洗改变数据(逐传感器delta归档)——修复旧E1的A/B臂16位小数相同缺陷",
     "results":results}
# 汇总
for mode in ["raw","sigma3","quantile"]:
    arms=[results[f"{mode}_s{s}"] for s in [42,123] if f"{mode}_s{s}" in results]
    if arms:
        out[f"{mode}_mean_unified"]=round(float(np.mean([a["unified"] for a in arms])),4)
        out[f"{mode}_mean_auc"]=round(float(np.mean([a["auc"] for a in arms])),4)
json.dump(out,open("/root/autodl-tmp/logs_results/e1_redo_cleaning.json","w"),indent=2)
print("\n汇总: raw=%.4f sigma3=%.4f quantile=%.4f (unified mean)"%(out.get("raw_mean_unified",0),out.get("sigma3_mean_unified",0),out.get("quantile_mean_unified",0)))
print("Saved: e1_redo_cleaning.json")
