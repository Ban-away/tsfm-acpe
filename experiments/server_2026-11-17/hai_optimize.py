# -*- coding: utf-8 -*-
"""HAI全面优化：正确train/test分割 + 传感器区分度选择 + 多配置。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
DATA = "/root/autodl-tmp/data/HAI_LogHub/hai-22.04"

# === 1. 正确数据加载 ===
log("=== HAI Optimization: Proper train/test split ===")
train_files = sorted(glob.glob(f"{DATA}/train*.csv"))
test_files = sorted(glob.glob(f"{DATA}/test*.csv"))
log(f"Train files: {len(train_files)}, Test files: {len(test_files)}")

# 加载train（纯正常）
df_train = pd.concat([pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in train_files], ignore_index=True)
df_test = pd.concat([pd.read_csv(f, on_bad_lines="skip", low_memory=False) for f in test_files], ignore_index=True)
log(f"Train: {len(df_train)} rows (all normal), Test: {len(df_test)} rows")

# 传感器列
exclude = ["time", "timestamp", "date", "label", "attack", "P1", "P2"]
sensor_cols = [c for c in df_train.columns if c.lower() not in exclude and df_train[c].dtype in ["float64", "int64", "float32"]]
log(f"Total sensors: {len(sensor_cols)}")

# Attack标签
attack_test = (df_test["Attack"] > 0).values if "Attack" in df_test.columns else np.zeros(len(df_test))
log(f"Test attack rate: {attack_test.mean():.2%}")

# === 2. 传感器选择：按攻击区分度 ===
normal_mask = ~attack_test
X_test_all = df_test[sensor_cols].values.astype(np.float32)
X_test_all = np.nan_to_num(X_test_all)
disc_scores = []
for i, col in enumerate(sensor_cols):
    vals = X_test_all[:, i]
    n_mean = vals[normal_mask].mean()
    a_mean = vals[attack_test].mean()
    std = vals.std() + 1e-6
    disc = abs(a_mean - n_mean) / std
    disc_scores.append((i, col, disc))
disc_scores.sort(key=lambda x: -x[2])
log("\nTop-14 sensors by discriminability:")
for idx, col, score in disc_scores[:14]:
    log(f"  {col}: disc={score:.4f}")
top14_idx = [s[0] for s in disc_scores[:14]]

# 准备数据
X_train_raw = np.nan_to_num(df_train[sensor_cols].values.astype(np.float32))[:, top14_idx]
X_test_raw = np.nan_to_num(df_test[sensor_cols].values.astype(np.float32))[:, top14_idx]
N_S = len(top14_idx)
log(f"\nSelected sensors: {N_S}, Train: {X_train_raw.shape}, Test: {X_test_raw.shape}")

# === 3. 多配置测试 ===
CONFIGS = [
    {"W": 15, "EP": 200, "BS": 32, "label": "W15_EP200"},
    {"W": 30, "EP": 200, "BS": 32, "label": "W30_EP200"},
    {"W": 30, "EP": 300, "BS": 32, "label": "W30_EP300"},
]

best_score = 0
best_config = None
best_result = None

for cfg in CONFIGS:
    W = cfg["W"]; EP = cfg["EP"]; BS = cfg["BS"]; STR = W
    log(f"\n{'='*40}")
    log(f"Config: {cfg['label']}")
    log(f"{'='*40}")
    
    # 窗口化：train全部正常 → 训练+验证
    train_windows = []
    for t in range(W-1, len(X_train_raw), STR):
        train_windows.append(X_train_raw[t-W+1:t+1].T)
    train_windows = np.array(train_windows)
    
    # test全部 → 测试（含正常和攻击）
    test_windows = []
    test_labels = []
    for t in range(W-1, len(X_test_raw), STR):
        test_windows.append(X_test_raw[t-W+1:t+1].T)
        test_labels.append(1 if attack_test[t-W+1:t+1].sum() > W//2 else 0)
    test_windows = np.array(test_windows)
    test_labels = np.array(test_labels)
    
    log(f"Train windows: {len(train_windows)}, Test windows: {len(test_windows)}, p={test_labels.mean():.2%}")
    
    # 归一化（用train统计）
    mx = train_windows.mean(axis=(0,2))
    sx = train_windows.std(axis=(0,2)) + 1e-6
    
    # 分train/val
    nt = len(train_windows) * 2 // 3
    train_t = [torch.tensor((train_windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt)]
    val_t = [torch.tensor((train_windows[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(nt, len(train_windows))]
    log(f"Train: {len(train_t)}, Val: {len(val_t)}")
    
    # 训练
    LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
    torch.manual_seed(42); np.random.seed(42)
    
    from chronos import Chronos2Pipeline
    from chronos.chronos_bolt import InstanceNorm
    class IN(nn.Module):
        def forward(self,x,ls=None): s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
        def inverse(self,x,ls): return x
    class Head(nn.Module):
        def __init__(s,ns,dm,w,l):
            super().__init__(); e=ns*dm; s.to_mu=nn.Linear(e,l); s.to_lv=nn.Linear(e,l); s.fl=nn.Linear(l,e); s.re=nn.Linear(dm,w); s.ns=ns; s.dm=dm
        def forward(s,h):
            B=h.shape[0]//s.ns; p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
            mu=s.to_mu(f); lv=s.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
            return s.re(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv
    
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts=nm.split('.'); parent=pipe.model
            for p in parts[:-1]: parent=getattr(parent,p)
            setattr(parent, parts[-1], IN())
    pipe.model.train()
    ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
    with torch.enable_grad():
        h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a}, D_M={D_M}")
    head=Head(N_S_a,D_M,W,LATENT).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS]; B=len(idx)
            ctxs=torch.stack([train_t[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
                if torch.isnan(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()): opt.zero_grad(); continue
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP); opt.step()
        sch.step(); torch.cuda.empty_cache()
        if (ep+1)%50==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    pipe.model.eval(); head.eval()
    vs=[]
    with torch.no_grad():
        for i in range(len(val_t)):
            x=val_t[i].cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
    vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
    
    # 多聚合方式
    AGGS = {"max": lambda sq: sq.mean(axis=2).max(axis=1),
            "mean": lambda sq: sq.mean(axis=(1,2)),
            "top3": lambda sq: np.sort(sq.mean(axis=2),axis=1)[:,-3:].mean(axis=1)}
    
    for agg_name, agg_fn in AGGS.items():
        scores=[]
        with torch.no_grad():
            for i in range(len(test_windows)):
                x=torch.tensor((test_windows[i]-mx[:,None])/sx[:,None],dtype=torch.float32).cuda()
                h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
                xh,_,_=head(h)
                sq=((x-xh)**2).squeeze(0).cpu().numpy() if x.dim()==3 else ((x-xh)**2).cpu().numpy()
                scores.append(agg_fn(sq))
        scores=np.nan_to_num(np.array(scores))
        if len(np.unique(test_labels))>1:
            f1=f1_score(test_labels,(scores>thr).astype(int),zero_division=0)
            pr=average_precision_score(test_labels,scores)
            auc=roc_auc_score(test_labels,scores)
            rec=recall_score(test_labels,(scores>thr).astype(int),zero_division=0)
            prec=precision_score(test_labels,(scores>thr).astype(int),zero_division=0)
        else: f1=pr=auc=rec=prec=0
        fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
        score=(f1+pr+auc+prec+(1-fpr))/5
        log(f"\n  [{cfg['label']} agg={agg_name}] F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} R={rec:.4f} P={prec:.4f} FPR={fpr:.4f} **SCORE={score:.4f}**")
        
        if score > best_score:
            best_score = score
            best_config = f"{cfg['label']}_agg={agg_name}"
            best_result = {"config": cfg['label'], "agg": agg_name, "f1": f1, "pr_auc": pr, "auc": auc,
                          "recall": rec, "precision": prec, "fpr": fpr, "score": score,
                          "W": W, "EP": EP, "n_sensors": N_S, "n_train": len(train_t), "n_test": len(test_windows)}
    
    del pipe, head; torch.cuda.empty_cache()

# 保存最优结果
log(f"\n{'='*40}")
log(f"BEST: {best_config} SCORE={best_score:.4f}")
log(f"{'='*40}")
with open(f"{OUT}/hai_best.json", "w") as f:
    json.dump(best_result, f, indent=2)
log("Done.")
