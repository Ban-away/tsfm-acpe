import torch, numpy as np, json, time, h5py, pandas as pd, sys, io
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
from momentfm import MOMENTPipeline

H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]
W = 512; STR = 512

with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    idx = np.where(df["unit"]==u)[0]; n = len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1

def make_windows(units, max_n=80):
    ws, ls = [], []
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[[f"s{i}" for i in range(14)]].values.astype(np.float32)
        y = ud["label"].values
        cand = [(t, 1 if y[t-W+1:t+1].sum() > W//2 else 0) for t in range(W-1, len(X), STR)]
        if len(cand) > max_n:
            idx = np.linspace(0, len(cand)-1, max_n).astype(int)
            cand = [cand[i] for i in idx]
        for t, l in cand:
            ws.append(X[t-W+1:t+1]); ls.append(l)
    return np.array(ws), np.array(ls)

X_val, y_val = make_windows(TRAIN_UNITS[:2], 30)   # 验证(正常段为主)
X_test, y_test = make_windows(TEST_UNITS, 60)
print(f"Val={len(X_val)} Test={len(X_test)} (anom={int(y_test.sum())})")

mm = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", task_name="reconstruction")
dev = "cuda"
mm = mm.to(dev)

def score_windows(X):
    """逐传感器MOMENT重构, 窗口分数=各传感器MSE均值"""
    out = []
    B = 8
    for i in range(0, len(X), B):
        xb = X[i:i+B]  # (b, 512, 14)
        # 每传感器: (b, 1, 512)
        pers = []
        for s in range(14):
            inp = torch.tensor(xb[:, :, s], dtype=torch.float32).unsqueeze(1).to(dev)
            with torch.no_grad():
                r = mm(x_enc=inp, input_mask=torch.ones(inp.shape[0], 512).to(dev))
            pers.append(((inp - r.reconstruction)**2).mean(dim=(1,2)).cpu())
        out += list(torch.stack(pers, dim=1).mean(dim=1).numpy())
    return np.array(out)

t0 = time.time()
vs = score_windows(X_val[y_val==0])
scores = score_windows(X_test)
print(f"推理耗时: {time.time()-t0:.0f}s")

pr = average_precision_score(y_test, scores); auc = roc_auc_score(y_test, scores)
thr = np.percentile(vs, 99)
pred = (scores > thr).astype(int)
f1 = f1_score(y_test, pred, zero_division=0); prec = precision_score(y_test, pred, zero_division=0)
fpr = float(np.mean(scores[y_test==0] > thr)) if (y_test==0).sum() > 0 else 0
score = (f1 + pr + auc + prec + (1-fpr))/5
res = {"experiment": "A3-completion: MOMENT zero-shot reconstruction baseline",
       "protocol": "DS02 engine-disjoint, W=512 (MOMENT硬约束, 任务定义与主线W=60不同——padding失真4-34倍或改窗), 零样本(无微调), 逐传感器重构MSE均值, P99(val)固定阈值",
       "f1": round(f1,4), "pr_auc": round(pr,4), "auc": round(auc,4), "precision": round(prec,4),
       "fpr": round(fpr,4), "unified_score": round(score,4),
       "caveat": "W=512 vs 主线W=60——窗口尺度不可比, 仅作基座能力参考(审查A3: MOMENT前向可行性的实证)",
       "time_s": round(time.time()-t0,1)}
json.dump(res, open("/root/autodl-tmp/logs_results/moment_zeroshot_ds02.json","w"), indent=2)
print(f"MOMENT零样本: F1={f1:.4f} AUC={auc:.4f} PR={pr:.4f} SCORE={score:.4f}")
print("Saved: moment_zeroshot_ds02.json")
