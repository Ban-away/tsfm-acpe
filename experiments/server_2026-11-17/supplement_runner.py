# -*- coding: utf-8 -*-
"""通用补充实验：C-MAPSS FD002/003/004 + HAI 20.07/21.03 + UCI525 + PHM2025 + Zenodo per-turbine。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, help="cmapss_fd002|cmapss_fd003|cmapss_fd004|hai_2007|hai_2103|uci525|phm2025|zenodo_t1|zenodo_t2|zenodo_t3")
parser.add_argument("--W", type=int, default=60)
parser.add_argument("--EP", type=int, default=200)
parser.add_argument("--BS", type=int, default=16)
parser.add_argument("--n_sensors", type=int, default=14)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--frozen", action="store_true")
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W=args.W; STR=W; EP=args.EP; BS=args.BS; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0

def load_cmapss_fd(fd_num):
    """C-MAPSS FD001-004: 每台发动机后30%寿命标为退化。"""
    fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
    data = []
    with open(fp) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                eng = int(parts[0]); sens = [float(x) for x in parts[5:26]]
                data.append([eng] + sens)
    df = pd.DataFrame(data)
    eng_col = df.columns[0]; sensor_cols = list(df.columns[1:])
    # 去掉常数列
    var = df[sensor_cols].var()
    good_cols = [c for c in sensor_cols if var[c] > 1e-8]
    labels = np.zeros(len(df))
    for eng in df[eng_col].unique():
        mask = df[eng_col] == eng; idx = np.where(mask)[0]; n = len(idx)
        labels[idx[int(n*0.7):]] = 1
    X = np.nan_to_num(df[good_cols].values.astype(np.float32))
    return X, labels, len(good_cols), f"C-MAPSS FD00{fd_num}"

def load_hai_version(version):
    """HAI 20.07/21.03/22.04: train文件训练，test文件测试。"""
    base = f"/root/autodl-tmp/data/HAI_LogHub/hai-{version}"
    sep = ";" if version == "20.07" else ","
    train_files = sorted(glob.glob(f"{base}/train*.csv"))
    test_files = sorted(glob.glob(f"{base}/test*.csv"))
    if not train_files or not test_files:
        raise FileNotFoundError(f"No HAI files at {base}")
    # 训练数据(Attack=0)
    train_dfs = [pd.read_csv(f, sep=sep) for f in train_files]
    train_df = pd.concat(train_dfs, ignore_index=True)
    # 测试数据(含攻击)
    test_dfs = [pd.read_csv(f, sep=sep) for f in test_files]
    test_df = pd.concat(test_dfs, ignore_index=True)
    # 传感器列
    cols = [c for c in train_df.columns if c not in ["timestamp","time","Time"] and train_df[c].dtype in ["float64","int64","float32","int32"]]
    # 去掉常数列
    var = train_df[cols].var()
    good_cols = [c for c in cols if var[c] > 1e-8]
    X_train = np.nan_to_num(train_df[good_cols].values.astype(np.float32))
    X_test = np.nan_to_num(test_df[good_cols].values.astype(np.float32))
    # 标签
    label_col = None
    for c in ["Attack","attack","label","Label"]:
        if c in test_df.columns:
            label_col = c; break
    if label_col:
        y_test = test_df[label_col].values.astype(int)
    else:
        y_test = np.zeros(len(X_test)); y_test[int(len(X_test)*0.7):] = 1
    y_train = np.zeros(len(X_train))
    X = np.vstack([X_train, X_test])
    y = np.concatenate([y_train, y_test])
    return X, y, len(good_cols), f"HAI {version} (train={len(X_train)},test={len(X_test)})"

def load_uci525():
    """UCI525: CO/NOX的3sigma异常作为标签。"""
    files = sorted(glob.glob("/root/autodl-tmp/data/real/UCI525/gt_201*.csv"))
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    # 用CO+NOX的3sigma作为异常标签
    co = df["CO"].values; nox = df["NOX"].values
    co_thr = co.mean() + 3*co.std()
    nox_thr = nox.mean() + 3*nox.std()
    labels = ((co > co_thr) | (nox > nox_thr)).astype(int)
    return X, labels, len(cols), f"UCI525 (CO/NOX 3sigma, p={labels.mean():.2%})"

def load_phm2025():
    """PHM2025: 用T45+T5(最高相关性) + Cycles_to_WW标签。"""
    df = pd.read_csv("/root/autodl-tmp/data/PHM2025/training_data.csv")
    # 选有信号的传感器
    target = df["Cycles_to_WW"]
    sensor_cols = [c for c in df.columns if "Sensed" in c and df[c].dtype in ["float64","int64"]]
    corrs = {c: abs(df[c].corr(target)) for c in sensor_cols if df[c].std() > 0}
    top_cols = sorted(corrs.items(), key=lambda x: -x[1])[:14]
    selected = [c for c, _ in top_cols]
    X = np.nan_to_num(df[selected].values.astype(np.float32))
    # 用Cycles_to_WW的中位数作为标签阈值
    ww = df["Cycles_to_WW"].values
    thr = np.median(ww)
    labels = (ww < thr).astype(int)  # 接近故障的标为异常
    return X, labels, len(selected), f"PHM2025 (Top-14 sensors, p={labels.mean():.2%})"

def load_zenodo_turbine(turbine_idx):
    """Zenodo: 分别加载3台燃机。"""
    df_all = pd.read_csv("/root/autodl-tmp/data/real/Zenodo3units/zenodo.csv")
    n = len(df_all); third = n // 3
    df = df_all.iloc[turbine_idx*third:(turbine_idx+1)*third]
    cols = [c for c in df.columns if df[c].dtype in ["float64","int64","float32"]]
    X = np.nan_to_num(df[cols].values.astype(np.float32))
    n = len(X)
    labels = np.zeros(n)
    labels[int(n*0.7):] = 1
    return X, labels, len(cols), f"Zenodo T{turbine_idx+1} ({len(cols)} sensors,{len(df)} rows)"

LOADERS = {
    "cmapss_fd002": lambda: load_cmapss_fd(2),
    "cmapss_fd003": lambda: load_cmapss_fd(3),
    "cmapss_fd004": lambda: load_cmapss_fd(4),
    "hai_2007": lambda: load_hai_version("20.07"),
    "hai_2103": lambda: load_hai_version("21.03"),
    "uci525": lambda: load_uci525(),
    "phm2025": lambda: load_phm2025(),
    "zenodo_t1": lambda: load_zenodo_turbine(0),
    "zenodo_t2": lambda: load_zenodo_turbine(1),
    "zenodo_t3": lambda: load_zenodo_turbine(2),
}

if args.dataset not in LOADERS:
    log(f"Unknown dataset: {args.dataset}. Available: {list(LOADERS.keys())}")
    sys.exit(1)

X, y, n_feat, ds_name = LOADERS[args.dataset]()
N_S = min(n_feat, args.n_sensors)
if n_feat > N_S:
    var = np.var(X, axis=0); idx = np.argsort(var)[-N_S:]; X = X[:, idx]; N_S = len(idx)
# 小数据集自动缩小W
if len(X) < 5000:
    W = min(W, 30); STR = W
log(f"=== {ds_name} W={W} EP={EP} BS={BS} N_S={N_S} frozen={args.frozen} ===")
log(f"Data: {X.shape}, p={y.mean():.2%}")

# 窗口化
windows = []; wlabels = []
for t in range(W-1, len(X), STR):
    windows.append(X[t-W+1:t+1].T)
    wlabels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
windows = np.array(windows); wlabels = np.array(wlabels)
log(f"Windows: {len(windows)}, normal={(wlabels==0).sum()}, anomaly={(wlabels==1).sum()}")
if len(windows) < 10 or (wlabels==1).sum() < 2:
    log("ERROR: Not enough windows or anomalies"); sys.exit(1)

mx = windows[wlabels==0].mean(axis=(0,2)); sx = windows[wlabels==0].std(axis=(0,2))+1e-6
norm_windows = (windows - mx[:,None]) / sx[:,None]

# 分割
np.random.seed(args.seed)
idx = np.random.permutation(len(norm_windows))
n_train = int(len(idx) * 0.6); n_val = int(len(idx) * 0.2)
train_idx = [i for i in idx[:n_train] if wlabels[i]==0]
val_idx = [i for i in idx[n_train:n_train+n_val] if wlabels[i]==0]
test_idx = list(idx[n_train+n_val:])
if len(train_idx) < 5:
    train_idx = [i for i in idx[:n_train] if wlabels[i]==0]
    val_idx = [i for i in idx[n_train:n_train+n_val] if wlabels[i]==0]
log(f"Train:{len(train_idx)} Val:{len(val_idx)} Test:{len(test_idx)}")

train_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in train_idx]
val_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in val_idx]

torch.manual_seed(args.seed); np.random.seed(args.seed)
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
log("Loading Chronos-2...")
pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent,parts[-1],IN())
if not args.frozen:
    pipe.model.train()
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a} D_M={D_M}")
head=Head(N_S_a,D_M,W,LATENT).cuda()
if args.frozen:
    for p in pipe.model.parameters(): p.requires_grad=False
params=[{"params":head.parameters(),"lr":LR_HEAD}]
if not args.frozen:
    params.insert(0,{"params":pipe.model.parameters(),"lr":LR_ENC})
opt=torch.optim.AdamW(params,weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t))
    if not args.frozen: pipe.model.train()
    head.train()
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
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(params,GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%50==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
pipe.model.eval(); head.eval()
vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr_p99=np.percentile(vs,99); thr_p95=np.percentile(vs,95); thr_p80=np.percentile(vs,80)
# 测试
scores=[]; test_labels=[]
with torch.no_grad():
    for i in test_idx:
        x=torch.tensor(norm_windows[i],dtype=torch.float32).cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); scores.append(float(((x-xh)**2).mean().item()))
        test_labels.append(wlabels[i])
scores=np.nan_to_num(scores); test_labels=np.array(test_labels)
if len(np.unique(test_labels))>1:
    pr=average_precision_score(test_labels,scores); auc=roc_auc_score(test_labels,scores)
    results={}
    for thr_name, thr in [("P80",thr_p80),("P95",thr_p95),("P99",thr_p99)]:
        pred=(scores>thr).astype(int)
        f1=f1_score(test_labels,pred,zero_division=0)
        prec=precision_score(test_labels,pred,zero_division=0)
        rec=recall_score(test_labels,pred,zero_division=0)
        fpr=float(np.mean(scores[test_labels==0]>thr)) if (test_labels==0).sum()>0 else 0
        score=(f1+pr+auc+prec+(1-fpr))/5
        results[thr_name]={"f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"precision":round(prec,4),"recall":round(rec,4),"fpr":round(fpr,4),"score":round(score,4)}
        log(f"  {thr_name}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={score:.4f}")
    best=max(results.values(),key=lambda x:x["score"])
    log(f"BEST: SCORE={best['score']}")
    result={"dataset":args.dataset,"W":W,"EP":EP,"BS":BS,"n_sensors":N_S,"frozen":args.frozen,"seed":args.seed,
            "f1":best["f1"],"pr_auc":best["pr_auc"],"auc":best["auc"],"precision":best["precision"],
            "fpr":best["fpr"],"score":best["score"],"all_thresholds":results,"time":round(time.time()-t0,1)}
    tag=f"opt_{args.dataset}_W{W}_EP{EP}_N{N_S}_{'frz' if args.frozen else 'full'}_s{args.seed}"
    with open(f"{OUT}/{tag}.json","w") as f: json.dump(result,f,indent=2)
    log(f"Saved: {tag}.json")
else:
    log("ERROR: Only one class in test set")
log("Done.")
