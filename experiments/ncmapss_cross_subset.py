# -*- coding: utf-8 -*-
"""N-CMAPSS跨子集验证：DS03/DS04/DS05，统一配置W=60/EP=300。

DS01/DS02已完成，补跑DS03(2引擎复杂)/DS04(多工况)/DS05(不同飞行条件)。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
import h5py, pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.data.windowing import window_ends

W=60; STR=60; EP=300; LR=0.002; DR=0.2; WD=0.001; BETA=0.001; BS=64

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

def load_ncmapss(ds_path):
    with h5py.File(ds_path, "r") as f:
        all_units = []
        for sp in ("dev", "test"):
            units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
            all_units.extend([(u, sp) for u in units])
    unit_data = {}
    with h5py.File(ds_path, "r") as f:
        for u, sp in all_units:
            A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; Wm = f[f"W_{sp}"][:]
            m = A[:, 0] == u; cyc = A[m, 1].astype(int); hs = A[m, 3].astype(float)
            unit_data[u] = {"X": X[m].astype(np.float32), "W": Wm[m].astype(np.float32),
                            "cyc": cyc, "hs": hs}
    for u in unit_data:
        hs = unit_data[u]["hs"]; cyc = unit_data[u]["cyc"]
        hs_c = pd.Series(hs).groupby(cyc).mean()
        t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
        unit_data[u]["t_s"] = t_s
    all_sorted = sorted(unit_data.keys())
    n_train = max(2, len(all_sorted) * 4 // 5)
    train_u = all_sorted[:n_train]; test_u = all_sorted[n_train:]
    all_X = [unit_data[u]["X"] for u in train_u if u in unit_data]
    all_W = [unit_data[u]["W"] for u in train_u if u in unit_data]
    ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0)+1e-6
    aw = np.concatenate(all_W); mw = aw.mean(0); sw = aw.std(0)+1e-6
    n_ch = all_X[0].shape[1]; n_w = all_W[0].shape[1]
    # 训练窗
    norm = []
    for u in train_u:
        if u not in unit_data: continue
        X, Wm, cyc = unit_data[u]["X"], unit_data[u]["W"], unit_data[u]["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                xn = (X[t-W+1:t+1]-mx)/sx; wn = (Wm[t-W+1:t+1].mean(0)-mw)/sw
                norm.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    return norm, unit_data, train_u, test_u, mx, sx, mw, sw, n_ch, n_w

def run_dataset(ds_name, ds_path):
    log(f"\n=== {ds_name} (W=60, EP=300) ===")
    t0 = time.time()
    norm, ud, tu, te, mx, sx, mw, sw, n_ch, n_w = load_ncmapss(ds_path)
    log(f"  机组:{len(ud)} 训练:{len(tu)} 测试:{len(te)} 训练窗:{len(norm)} 通道:{n_ch} 工况:{n_w}")
    if len(norm) < 50:
        log(f"  训练窗太少({len(norm)}<50)，跳过")
        return {"error": f"训练窗太少({len(norm)})"}
    if len(te) < 1:
        log(f"  无测试机组，跳过")
        return {"error": "无测试机组"}
    # 训练
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    model = iTransVAEFiLM(n_ch, W, 128, 4, 3, 64, n_w, DR).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    tx = torch.stack([t[0] for t in norm]).cuda(); tc = torch.stack([t[1] for t in norm]).cuda()
    for ep in range(EP):
        perm = np.random.permutation(len(norm)); model.train()
        for bi in range(0, len(perm), BS):
            idx=perm[bi:bi+BS]; bx=tx[idx]; bc=tc[idx]
            xh,mu,lv=model(bx,bc)
            r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
            loss=r+BETA*kl; opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        sch.step()
        if (ep+1)%100==0: log(f"    Ep {ep+1}: loss={loss.item():.4f}")
    # 阈值
    model.eval(); train_err=[]
    with torch.no_grad():
        for bi in range(0,len(tx),BS):
            bx=tx[bi:bi+BS]; bc=tc[bi:bi+BS]
            xh,_,_=model(bx,bc); sq=(bx-xh)**2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    # 评测
    all_s=[]; all_y=[]; all_yl=[]; details=[]
    for u in te:
        if u not in ud: continue
        td=ud[u]; X,Wm,cyc=td["X"],td["W"],td["cyc"]; t_s=td["t_s"]
        wt=window_ends(X.shape[0],W,1,STR); sc=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            bx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            bc=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=model(bx,bc); sq=(bx-xh)**2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc=np.array(sc[:len(wt)]); wt_cyc=np.array([cyc[t] for t in wt])
        y=wt_cyc>=t_s; yl=wt_cyc>=t_s+0.5*(cyc.max()-t_s)
        all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)
        consec=0; alarm=-1
        for i,e in enumerate(sc):
            if e>thr: consec+=1
            else: consec=0
            if consec>=3 and alarm<0: alarm=i
        if alarm>=0:
            d_val=int(wt_cyc[alarm]-t_s)
            details.append({"unit":u,"delay":d_val,"early":d_val<0})
        else: details.append({"unit":u,"delay":None,"early":False})
    all_s=np.asarray(all_s,dtype=np.float64); all_y=np.asarray(all_y,dtype=bool); all_yl=np.asarray(all_yl,dtype=bool)
    auc_l=roc_auc_score(all_yl,all_s) if len(np.unique(all_yl))>1 else 0
    auc_f=roc_auc_score(all_y,all_s) if len(np.unique(all_y))>1 else 0
    pred=all_s>thr
    TP=int(np.sum(pred&all_y)); FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y)); TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0; rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0; fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    n_early=sum(1 for d in details if d["early"])
    r={"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),"prec":float(prec),
       "rec":float(rec),"fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),
       "n_early":n_early,"n_units":len(details),"train_windows":len(norm),
       "n_train_units":len(tu),"n_test_units":len(te),"unit_details":details}
    log(f"  AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f} F1={f1:.4f}")
    log(f"  误报率={fpr:.4f} 漏报率={fnr:.4f} 准确率={acc:.4f} 提前={n_early}/{len(details)} ({time.time()-t0:.0f}s)")
    del model,tx,tc; gc.collect(); torch.cuda.empty_cache()
    return r

# ============================================================
data_dir = "/root/autodl-tmp/data/N-CMAPSS/data_set"
datasets = [
    ("DS03", f"{data_dir}/N-CMAPSS_DS03-012.h5"),
    ("DS04", f"{data_dir}/N-CMAPSS_DS04.h5"),
    ("DS05", f"{data_dir}/N-CMAPSS_DS05.h5"),
    ("DS06", f"{data_dir}/N-CMAPSS_DS06.h5"),
    ("DS07", f"{data_dir}/N-CMAPSS_DS07.h5"),
    ("DS08a", f"{data_dir}/N-CMAPSS_DS08a-009.h5"),
    ("DS08c", f"{data_dir}/N-CMAPSS_DS08c-008.h5"),
    ("DS08d", f"{data_dir}/N-CMAPSS_DS08d-010.h5"),
]

results = {}
for name, path in datasets:
    try:
        results[name] = run_dataset(name, path)
    except Exception as e:
        log(f"  {name} 失败: {e}")
        results[name] = {"error": str(e)}

# 汇总
log(f"\n{'='*70}")
log(f"=== N-CMAPSS跨子集汇总（统一W=60/EP=300）===")
log(f"{'='*70}")
log(f"{'子集':<8} {'机组':<6} {'训练窗':<8} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*80)
for name in ["DS03","DS04","DS05","DS06","DS07","DS08a","DS08c","DS08d"]:
    r = results.get(name, {})
    if "error" in r:
        log(f"  {name:<8} {r['error']}")
    else:
        log(f"  {name:<8} {r['n_train_units']+r['n_test_units']:<6} {r['train_windows']:<8} {r['auc_late']:<10.4f} {r['auc_full']:<10.4f} {r['f1']:<8.4f} {r['fpr']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f} {r['n_early']}/{r['n_units']}")
# 已有结果引用
log(f"  {'DS02':<8} {'9':<6} {'2256':<8} {'0.986':<10} {'0.892':<10} {'0.878':<8} {'0.115':<8} {'0.180':<8} {'0.839':<8} 4/4  (5种子)")
log(f"  {'DS01':<8} {'10':<6} {'2256':<8} {'0.988':<10} {'0.908':<10} {'0.817':<8} {'0.077':<8} {'0.292':<8} {'0.763':<8} 0/2")

with open(f"{RES}/ncmapss_cross_subset.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n保存: {RES}/ncmapss_cross_subset.json")
log("DONE")
