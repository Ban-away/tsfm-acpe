# -*- coding: utf-8 -*-
"""消融基准：在5000窗口+EP=50条件下跑full（完整框架）+ 冻结编码器失效分析。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd, argparse
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, required=True, help="full|frozen_direct")
args = parser.parse_args()

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=60; EP=50; BS=32; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]
df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(14): df[f"s{i}"] = X_s[:, i]
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"]==u; idx = np.where(mask)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]
N_S = 14

def make_windows(units):
    windows=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32); y = ud["label"].values
        for t in range(W-1, len(X), STR):
            windows.append(X[t-W+1:t+1].T); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

X_train, y_train = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
mx = X_train[y_train==0].mean(axis=(0,2)); sx = X_train[y_train==0].std(axis=(0,2))+1e-8
train_t = [torch.tensor((X_train[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in np.where(y_train==0)[0]]
val_t = train_t[:len(train_t)//5]; train_t = train_t[len(train_t)//5:]
# 采样5000
log(f"=== {args.mode} === Train:{len(train_t)} Test:{len(X_test)}")

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self,x,ls=None):
        s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x

class Head(nn.Module):
    def __init__(self, ns, dm, w, lat):
        super().__init__(); e=ns*dm
        self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
        self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w); self.ns=ns; self.dm=dm
    def forward(self, h, ctx=None):
        B=h.shape[0]//self.ns
        p=h[:,:-2,:].mean(1).reshape(B,self.ns,self.dm); f=p.reshape(B,-1)
        mu=self.to_mu(f); lv=self.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        h_dec=self.fl(z).reshape(B,self.ns,self.dm)
        return self.re(h_dec),mu,lv

log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

if args.mode == "full":
    # 完整框架：IdentityNorm + VAE + 微调
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split("."); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    use_frozen = False
elif args.mode == "frozen_direct":
    # 直接迁移：冻结编码器 + 保留InstanceNorm + 简单检测头(无VAE)
    pipe.model.eval()
    for p in pipe.model.parameters(): p.requires_grad = False
    use_frozen = True

ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
if use_frozen:
    with torch.no_grad(): h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
else:
    with torch.enable_grad(): h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
log(f"N_S={N_S_a} D_M={D_M} frozen={use_frozen}")

head = Head(N_S_a, D_M, W, LATENT).cuda()
if use_frozen:
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
else:
    opt = torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
t0 = time.time()

for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    if not use_frozen: pipe.model.train()
    head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_t[i] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        if use_frozen:
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            with torch.enable_grad():
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction="none").sum((1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = r + BETA*kl
        else:
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction="none").sum((1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = r + BETA*kl
        if torch.isnan(loss): opt.zero_grad(); continue
        opt.zero_grad(); loss.backward()
        if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
        torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1) % 25 == 0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()
vs = []
with torch.no_grad():
    for i in range(len(val_t)):
        x = val_t[i].cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        vs.append(float(((x - xh) ** 2).mean().item()))
vs = np.nan_to_num(vs); thr = np.percentile(vs, 99)
scores = []
with torch.no_grad():
    for i in range(len(X_test)):
        x = torch.tensor((X_test[i] - mx[:, None]) / sx[:, None], dtype=torch.float32).cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        scores.append(float(((x - xh) ** 2).mean().item()))
scores = np.array(scores)
if len(np.unique(y_test)) > 1:
    pr = average_precision_score(y_test, scores); auc = roc_auc_score(y_test, scores)
    f1 = f1_score(y_test, (scores > thr).astype(int), zero_division=0)
    prec = precision_score(y_test, (scores > thr).astype(int), zero_division=0)
    rec = recall_score(y_test, (scores > thr).astype(int), zero_division=0)
    fpr = float(np.mean(scores[y_test == 0] > thr)) if (y_test == 0).sum() > 0 else 0
    score = (f1 + pr + auc + prec + (1 - fpr)) / 5
    log(f"BEST: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    result = {"mode": args.mode, "f1": round(f1,4), "pr_auc": round(pr,4), "auc": round(auc,4),
              "precision": round(prec,4), "fpr": round(fpr,4), "score": round(score,4)}
    with open(f"{OUT}/ablation_{args.mode}.json", "w") as f: json.dump(result, f, indent=2)
    log(f"Saved: ablation_{args.mode}.json")
log("Done.")
