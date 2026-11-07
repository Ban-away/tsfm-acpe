# -*- coding: utf-8 -*-
"""DS01新配置（修复numpy类型错误）。"""
import sys, os, json, torch, torch.nn as nn, numpy as np, random, gc, h5py, pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = __import__("io").TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/code/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

W=60; STR=60; EP=300; LR=0.002; DROPOUT=0.2; WD=0.001; BETA=0.001; BS=64

class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.2):
        super().__init__(); self.n_ch=n_ch; self.dm=dm
        self.ve=nn.Linear(win,dm); self.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        self.enc=nn.TransformerEncoder(el,nl); ed=n_ch*dm
        self.mu=nn.Linear(ed,la); self.lv=nn.Linear(ed,la)
        self.film=nn.Linear(cd,la*2); self.fl=nn.Linear(la,ed); self.rc=nn.Linear(dm,win)
    def forward(self,x,cond):
        B=x.shape[0]; h=self.ve(x)+self.pe; h=self.enc(h).reshape(B,-1)
        mu=self.mu(h); lv=self.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=self.film(cond).chunk(2,-1); z=z*(1+g)+b
        h2=self.fl(z).reshape(B,self.n_ch,self.dm); return self.rc(h2),mu,lv

def compute_full_metrics(all_s, all_y, all_yl, thr):
    # 修复：强制类型转换
    all_s = np.asarray(all_s, dtype=np.float64)
    all_y = np.asarray(all_y, dtype=bool)
    all_yl = np.asarray(all_yl, dtype=bool)
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    pred = all_s > thr
    TP = int(np.sum(pred & all_y)); FP = int(np.sum(pred & ~all_y))
    FN = int(np.sum(~pred & all_y)); TN = int(np.sum(~pred & ~all_y))
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    _t=TP+FP+FN+TN; acc=(TP+TN)/_t if _t>0 else 0
    return {"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
            "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
            "fnr":float(fnr),"acc":float(acc)}

# === 加载DS01 ===
ds_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
log(f"加载DS01: {ds_path}")
with h5py.File(ds_path, "r") as f:
    all_units = []
    for sp in ("dev", "test"):
        units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
        all_units.extend([(u, sp) for u in units])

unit_data = {}
with h5py.File(ds_path, "r") as f:
    for u, sp in all_units:
        A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; Wm = f[f"W_{sp}"][:]
        m = A[:, 0] == u
        cyc = A[m, 1].astype(int); hs = A[m, 3].astype(float)
        unit_data[u] = {"X": X[m].astype(np.float32), "W": Wm[m].astype(np.float32),
                        "cyc": cyc, "hs": hs, "first_row": int(np.argmax(m))}

for u in unit_data:
    hs = unit_data[u]["hs"]; cyc = unit_data[u]["cyc"]
    hs_c = pd.Series(hs).groupby(cyc).mean()
    t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
    unit_data[u]["t_s"] = t_s

train_units = [u for u in sorted(unit_data.keys())[:8]]
test_units = [u for u in sorted(unit_data.keys())[8:]]
log(f"训练机组:{train_units}, 测试机组:{test_units}")

all_train_X = [unit_data[u]["X"] for u in train_units if u in unit_data]
all_train_W = [unit_data[u]["W"] for u in train_units if u in unit_data]
ax = np.concatenate(all_train_X); mx = ax.mean(0); sx = ax.std(0)+1e-6
aw = np.concatenate(all_train_W); mw = aw.mean(0); sw = aw.std(0)+1e-6
n_ch = next(iter(unit_data.values()))["X"].shape[1]
n_w = next(iter(unit_data.values()))["W"].shape[1]

norm_tensors = []
for u in train_units:
    if u not in unit_data: continue
    X, Wm, cyc = unit_data[u]["X"], unit_data[u]["W"], unit_data[u]["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < 3:
            xn = (X[t-W+1:t+1]-mx)/sx; wn = (Wm[t-W+1:t+1].mean(0)-mw)/sw
            norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
log(f"训练窗:{len(norm_tensors)}, 通道:{n_ch}, 工况:{n_w}")

# === 训练 ===
torch.manual_seed(42); np.random.seed(42); random.seed(42)
model = iTransVAEFiLM(n_ch, W, 128, 4, 3, 64, n_w, DROPOUT).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
tx = torch.stack([t[0] for t in norm_tensors]).cuda()
tc = torch.stack([t[1] for t in norm_tensors]).cuda()
log("训练...")
for ep in range(EP):
    perm = np.random.permutation(len(norm_tensors)); model.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; bx = tx[idx]; bc = tc[idx]
        xh, mu, lv = model(bx, bc)
        r = nn.functional.mse_loss(xh, bx, reduction='none').sum((1,2)).mean()
        kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
        loss = r + BETA * kl; opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    sch.step()
    if (ep+1) % 100 == 0: log(f"  Ep {ep+1}: loss={loss.item():.4f}")

# === 训练误差设阈值 ===
model.eval(); train_err = []
with torch.no_grad():
    for bi in range(0, len(tx), BS):
        bx = tx[bi:bi+BS]; bc = tc[bi:bi+BS]
        xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
        train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
thr = np.percentile(np.array(train_err), 95)
log(f"阈值(P95训练): {thr:.6f}")

# === 评测 ===
all_s = []; all_y = []; all_yl = []
for u in test_units:
    if u not in unit_data: continue
    td = unit_data[u]
    X, Wm, cyc = td["X"], td["W"], td["cyc"]; t_s = td["t_s"]
    wt = window_ends(X.shape[0], W, 1, STR)
    sc = []
    for bi in range(0, len(wt), BS):
        wb = wt[bi:bi+BS]
        bx = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
        bc = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
            sc.extend(sq.mean(2).max(1).values.cpu().numpy())
    sc = np.array(sc[:len(wt)])
    wt_cyc = np.array([cyc[t] for t in wt])
    y = wt_cyc >= t_s
    yl = wt_cyc >= t_s + 0.5*(cyc.max()-t_s)
    all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)

r = compute_full_metrics(np.array(all_s), np.array(all_y), np.array(all_yl), thr)
log(f"\n=== DS01结果(新配置 W=60, EP=300) ===")
log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f} F1={r['f1']:.4f}")
log(f"  精确率={r['prec']:.4f} 召回率={r['rec']:.4f}")
log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")
log(f"  旧结果: AUC=0.934 (W=90/EP=50)")
log(f"  新结果: AUC={r['auc_late']:.4f} (W=60/EP=300)")

with open(f"{RES}/ds01_new_config.json", "w") as f:
    json.dump(r, f, indent=2, default=str)
log(f"保存: {RES}/ds01_new_config.json")
log("DONE")
