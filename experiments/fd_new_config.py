# -*- coding: utf-8 -*-
"""FD001/FD004新配置补跑（全量数据，W=60/EP=300）。
之前因EP=300过拟合导致FPR=100%用旧配置，现用全量数据补跑新配置完整指标。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
import pandas as pd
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

def load_cmapss(fd, max_train, max_test):
    data_dir = "/root/autodl-tmp/pilot/data/C-MAPSS"
    names = ["unit","cycle","op1","op2","op3"] + [f"s{i}" for i in range(1,22)]
    df = pd.read_csv(os.path.join(data_dir, f"train_{fd}.txt"), sep=r"\s+", header=None, names=names)
    EXCLUDE = {"s1","s5","s6","s10","s16","s18","s19"}
    KEEP = [f"s{i}" for i in range(1,22) if f"s{i}" not in EXCLUDE]; OP=["op1","op2","op3"]
    all_units = sorted(df["unit"].unique())
    train_u = all_units[:max_train]; test_u = all_units[max_train:max_train+max_test]
    def get_onset(u):
        udf = df[df["unit"]==u].sort_values("cycle"); n=len(udf); rul=n-np.arange(n)
        return int(np.argmax(rul<125)) if (rul<125).any() else n
    all_X=[]; norm=[]
    for u in train_u:
        udf=df[df["unit"]==u].sort_values("cycle")
        X=udf[KEEP].to_numpy(np.float32); Wm=udf[OP].to_numpy(np.float32)
        cyc=udf["cycle"].to_numpy(int); onset=get_onset(u); all_X.append(X)
        wt=window_ends(X.shape[0],W,1,STR)
        for t in wt:
            if t<onset: norm.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(0)))
    ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
    aw=np.concatenate([df[df["unit"]==u][OP].to_numpy(np.float32) for u in train_u])
    mw=aw.mean(0); sw=aw.std(0)+1e-6
    norm_t=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32), torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in norm]
    test_data={}
    for u in test_u:
        udf=df[df["unit"]==u].sort_values("cycle")
        test_data[u]={"X":udf[KEEP].to_numpy(np.float32),"W":udf[OP].to_numpy(np.float32),
                       "cyc":udf["cycle"].to_numpy(int),"onset":get_onset(u)}
    return norm_t, test_data, mx, sx, mw, sw, len(KEEP), len(OP)

def run_fd(fd, max_train, max_test, name):
    log(f"\n=== {name} (新配置 W={W},EP={EP}, 全量{max_train+max_test}机组) ===")
    norm, td, mx, sx, mw, sw, n_ch, n_w = load_cmapss(fd, max_train, max_test)
    log(f"  训练窗:{len(norm)} 通道:{n_ch} 工况:{n_w} 测试机组:{len(td)}")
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
    # 训练阈值
    model.eval(); train_err=[]
    with torch.no_grad():
        for bi in range(0,len(tx),BS):
            bx=tx[bi:bi+BS]; bc=tc[bi:bi+BS]
            xh,_,_=model(bx,bc); sq=(bx-xh)**2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    # 评测
    all_s=[]; all_y=[]; all_yl=[]; details=[]
    for u,d in td.items():
        X,Wm,cyc,onset=d["X"],d["W"],d["cyc"],d["onset"]
        wt=window_ends(X.shape[0],W,1,STR); sc=[]
        for bi in range(0,len(wt),BS):
            wb=wt[bi:bi+BS]
            bx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            bc=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                xh,_,_=model(bx,bc); sq=(bx-xh)**2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc=np.array(sc[:len(wt)]); wt_cyc=np.array([cyc[t] for t in wt])
        y=wt_cyc>=onset; yl=wt_cyc>=onset+0.5*(cyc.max()-onset)
        all_s.extend(sc); all_y.extend(y); all_yl.extend(yl)
        consec=0; alarm=-1
        for i,e in enumerate(sc):
            if e>thr: consec+=1
            else: consec=0
            if consec>=3 and alarm<0: alarm=i
        if alarm>=0:
            d_val=int(wt_cyc[alarm]-onset)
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
       "n_early":n_early,"n_units":len(details),"unit_details":details}
    log(f"  AUC(late)={auc_l:.4f} AUC(full)={auc_f:.4f} F1={f1:.4f}")
    log(f"  误报率={fpr:.4f} 漏报率={fnr:.4f} 准确率={acc:.4f} 提前={n_early}/{len(details)}")
    del model,tx,tc; gc.collect(); torch.cuda.empty_cache()
    return r

results = {}
results["FD001_new"] = run_fd("FD001", 80, 20, "FD001新配置")
results["FD004_new"] = run_fd("FD004", 200, 49, "FD004新配置")

log(f"\n{'='*70}")
log(f"=== FD001/FD004 新旧配置完整对比（全量数据）===")
log(f"{'='*70}")
log(f"{'数据集':<10} {'配置':<10} {'AUC(late)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*64)
# 旧配置结果（从formal_experiment.json读取）
import json as j
try:
    with open(f"{RES}/formal_experiment.json") as f:
        old = j.load(f)
    for name in ["FD001","FD004"]:
        r=old.get(name,{})
        log(f"  {name:<10} {'旧(W90)':<10} {r.get('auc_late',0):<10.4f} {r.get('f1',0):<8.4f} {r.get('fpr',0):<8.4f} {r.get('fnr',0):<8.4f} {r.get('acc',0):<8.4f} {r.get('n_early',0)}/{r.get('n_units',0)}")
except: pass
for name,key in [("FD001","FD001_new"),("FD004","FD004_new")]:
    r=results[key]
    log(f"  {name:<10} {'新(W60)':<10} {r['auc_late']:<10.4f} {r['f1']:<8.4f} {r['fpr']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f} {r['n_early']}/{r['n_units']}")

with open(f"{RES}/fd_new_config_full.json","w") as f:
    j.dump(results,f,indent=2,default=str)
log(f"\n保存: {RES}/fd_new_config_full.json")
log("DONE")
