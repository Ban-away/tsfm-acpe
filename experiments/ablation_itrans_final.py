# -*- coding: utf-8 -*-
"""iTrans-VAE-FiLM 正式消融实验（最终架构+最终配置）。

架构: iTrans（d_model=128, 3层Transformer, 从头训练）
配置: W=60, EP=300, lr=0.002, dropout=0.2, wd=0.001（与最终方案完全一致）
种子: [42, 123]（2种子，与历史消融一致）

消融实验:
1. 完整方案（VAE+FiLM+重构）—— 基线
2. 移除VAE（确定性latent，无reparameterize）—— 验证VAE正则化必要性
3. 移除FiLM（无条件化，工况不参与）—— 验证FiLM工况条件化必要性

注: InstanceNorm消融不在iTrans上做（iTrans设计上无InstanceNorm），
该发现保留为Chronos-2上的动机（为什么选择iTrans而非Chronos-2的原因）。

数据: N-CMAPSS DS02, train[2,5,10,16,18]健康段, test[11,14,15,20]
阈值: 训练数据P95（与最终方案一致）
指标: AUC(late/full) + F1 + P/R + FPR/FNR + acc + 检测延迟
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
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

# === 最终配置（与ep_optimize.py完全一致）===
W=60; STR=60; EP=300; LR=0.002; DROPOUT=0.2; WD=0.001; BETA=0.001; BS=64
SEEDS=[42, 123]

cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

# 归一化
all_X_raw=[adapter.load_unit(u)["X"] for u in tu]
ax=np.concatenate(all_X_raw);mx=ax.mean(0);sx=ax.std(0)+1e-6
all_W_raw=[adapter.load_unit(u)["W"] for u in tu]
aw=np.concatenate(all_W_raw);mw=aw.mean(0);sw=aw.std(0)+1e-6

# 配对训练数据
train_pairs=[]
for u in tu:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_pairs.append(((X[t-W+1:t+1]-mx)/sx,(Wm[t-W+1:t+1].mean(0)-mw)/sw))

# 测试数据
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"windows":np.array([(X[t-W+1:t+1]-mx)/sx for t in wt]),
                  "wm_norm":np.array([(Wm[t-W+1:t+1].mean(0)-mw)/sw for t in wt]),
                  "wt":wt,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s))}
log(f"训练窗:{len(train_pairs)}, 通道:{N_CH}, 工况:{N_W}, 配置:W={W}/EP={EP}/lr={LR}/wd={WD}")

# === 模型定义（支持消融）===
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.2, use_vae=True, use_film=True):
        super().__init__(); self.n_ch=n_ch; self.dm=dm
        self.use_vae=use_vae; self.use_film=use_film
        self.ve=nn.Linear(win,dm); self.pe=nn.Parameter(torch.randn(1,n_ch,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        self.enc=nn.TransformerEncoder(el,nl); ed=n_ch*dm
        if use_vae:
            self.mu=nn.Linear(ed,la); self.lv=nn.Linear(ed,la)
        else:
            # 确定性latent（无reparameterize）
            self.to_z=nn.Sequential(nn.Linear(ed,la),nn.GELU(),nn.Dropout(dr))
        if use_film:
            self.film=nn.Linear(cd,la*2)
        self.fl=nn.Linear(la,ed); self.rc=nn.Linear(dm,win)
    def forward(self,x,cond=None):
        B=x.shape[0]; h=self.ve(x)+self.pe; h=self.enc(h).reshape(B,-1)
        if self.use_vae:
            mu=self.mu(h); lv=self.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        else:
            mu=None; lv=None; z=self.to_z(h)
        if self.use_film and cond is not None:
            g,b=self.film(cond).chunk(2,-1); z=z*(1+g)+b
        h2=self.fl(z).reshape(B,self.n_ch,self.dm); return self.rc(h2),mu,lv

# === 训练+评测函数 ===
def run_one(config_name, use_vae, use_film, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model=iTransVAEFiLM(N_CH,W,128,4,3,64,N_W,DROPOUT,use_vae,use_film).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    # 训练张量
    train_x=torch.stack([torch.tensor(d[0].T,dtype=torch.float32) for d in train_pairs]).cuda()
    train_c=torch.stack([torch.tensor(d[1],dtype=torch.float32) for d in train_pairs]).cuda()
    for ep in range(EP):
        perm=np.random.permutation(len(train_pairs)); model.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS]; bx=train_x[idx]; bc=train_c[idx]
            xh,mu,lv=model(bx,bc)
            r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
            if use_vae:
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss=r+BETA*kl
            else:
                loss=r
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        sch.step()
        if (ep+1)%100==0: log(f"    {config_name} s{seed} Ep {ep+1}: loss={loss.item():.4f}")
    # 训练阈值
    model.eval(); train_err=[]
    with torch.no_grad():
        for bi in range(0,len(train_x),BS):
            bx=train_x[bi:bi+BS]; bc=train_c[bi:bi+BS]
            xh,_,_=model(bx,bc); sq=(bx-xh)**2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    # 评测
    all_s=[];all_y=[];all_yl=[];details=[]
    for u in TEST:
        wt_t=torch.tensor(test_data[u]["windows"].transpose(0,2,1),dtype=torch.float32).cuda()
        wc_t=torch.tensor(test_data[u]["wm_norm"],dtype=torch.float32).cuda()
        sc=[]
        with torch.no_grad():
            for bi in range(0,len(wt_t),BS):
                bx=wt_t[bi:bi+BS]; bc=wc_t[bi:bi+BS]
                xh,_,_=model(bx,bc); sq=(bx-xh)**2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc=np.array(sc[:len(test_data[u]["wt"])])
        all_s.extend(sc); all_y.extend(test_data[u]["y"]); all_yl.extend(test_data[u]["yl"])
        # 检测延迟
        cyc=test_data[u]["cyc"]; t_s=test_data[u]["t_s"]; wt=test_data[u]["wt"]
        consec=0; alarm=-1
        for i,e in enumerate(sc):
            if e>thr: consec+=1
            else: consec=0
            if consec>=3 and alarm<0: alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else t_s
            d_val=int(wt_cyc[alarm]-t_s_cyc)
            details.append({"unit":u,"delay":d_val,"early":d_val<0})
        else:
            details.append({"unit":u,"delay":None,"early":False})
    # 指标
    all_s=np.asarray(all_s,dtype=np.float64)
    all_y=np.asarray(all_y,dtype=bool)
    all_yl=np.asarray(all_yl,dtype=bool)
    auc_l=roc_auc_score(all_yl,all_s) if len(np.unique(all_yl))>1 else 0
    auc_f=roc_auc_score(all_y,all_s) if len(np.unique(all_y))>1 else 0
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0
    rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0
    fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    n_early=sum(1 for d in details if d["early"])
    del model,train_x,train_c; gc.collect(); torch.cuda.empty_cache()
    return {"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
            "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
            "fnr":float(fnr),"acc":float(acc),"n_early":n_early,
            "n_units":len(details),"seed":seed,"loss":float(loss.item())}

# ============================================================
# Main: 3配置 × 2种子 = 6次训练
# ============================================================
configs=[
    ("full", True, True, "完整方案(VAE+FiLM)"),
    ("noVAE", False, True, "移除VAE(确定性)"),
    ("noFiLM", True, False, "移除FiLM(无条件)"),
]

all_results={}
for config_name, use_vae, use_film, desc in configs:
    log(f"\n{'='*60}")
    log(f"=== {desc} (use_vae={use_vae}, use_film={use_film}) ===")
    log(f"{'='*60}")
    seed_results=[]
    for seed in SEEDS:
        t0=time.time()
        r=run_one(config_name, use_vae, use_film, seed)
        seed_results.append(r)
        log(f"  s{seed}: AUC={r['auc_late']:.4f} F1={r['f1']:.4f} FPR={r['fpr']:.4f} FNR={r['fnr']:.4f} acc={r['acc']:.4f} early={r['n_early']}/{r['n_units']} ({time.time()-t0:.0f}s)")
    all_results[config_name]={"desc":desc,"use_vae":use_vae,"use_film":use_film,"seeds":seed_results}
    # 2种子均值
    auc_mean=np.mean([r["auc_late"] for r in seed_results])
    f1_mean=np.mean([r["f1"] for r in seed_results])
    log(f"  2种子均值: AUC={auc_mean:.4f} F1={f1_mean:.4f}")

# === 汇总 ===
log(f"\n{'='*70}")
log(f"=== iTrans-VAE-FiLM 正式消融实验汇总（最终架构+最终配置）===")
log(f"{'='*70}")
log(f"{'配置':<20} {'s42 AUC':<10} {'s123 AUC':<10} {'均值':<10} {'vs完整':<10} {'s42 F1':<8} {'均值F1':<8}")
log("-"*76)
full_mean=np.mean([r["auc_late"] for r in all_results["full"]["seeds"]])
for config_name, use_vae, use_film, desc in configs:
    rs=all_results[config_name]["seeds"]
    s42_auc=rs[0]["auc_late"]; s123_auc=rs[1]["auc_late"]
    mean_auc=np.mean([r["auc_late"] for r in rs])
    mean_f1=np.mean([r["f1"] for r in rs])
    delta=mean_auc-full_mean
    log(f"  {desc:<20} {s42_auc:<10.4f} {s123_auc:<10.4f} {mean_auc:<10.4f} {delta:+.4f}    {rs[0]['f1']:<8.4f} {mean_f1:<8.4f}")

log(f"\n=== 完整指标（2种子均值）===")
log(f"{'配置':<20} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'误报率':<8} {'漏报率':<8} {'准确率':<8} {'提前':<6}")
log("-"*70)
for config_name, use_vae, use_film, desc in configs:
    rs=all_results[config_name]["seeds"]
    auc_l=np.mean([r["auc_late"] for r in rs])
    auc_f=np.mean([r["auc_full"] for r in rs])
    f1=np.mean([r["f1"] for r in rs])
    fpr=np.mean([r["fpr"] for r in rs])
    fnr=np.mean([r["fnr"] for r in rs])
    acc=np.mean([r["acc"] for r in rs])
    ne=int(np.mean([r["n_early"] for r in rs]))
    log(f"  {desc:<20} {auc_l:<10.4f} {auc_f:<10.4f} {f1:<8.4f} {fpr:<8.4f} {fnr:<8.4f} {acc:<8.4f} {ne}/4")

# 保存
with open(f"{RES}/ablation_itrans_final.json","w") as f:
    json.dump(all_results,f,indent=2,default=str)
log(f"\n保存: {RES}/ablation_itrans_final.json")
log("DONE")
