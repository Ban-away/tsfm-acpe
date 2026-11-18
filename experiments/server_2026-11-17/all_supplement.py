# -*- coding: utf-8 -*-
"""补充实验：MOMENT对比 + LSTM-AE/VAE + noRecon消融。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd, argparse
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, required=True, help="moment|lstm_ae|lstm_vae|norecon")
parser.add_argument("--gpu", type=int, default=0)
args = parser.parse_args()

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=60; EP=50; BS=32; LATENT=64; BETA=0.001; WD=0.001; LR=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

# 加载数据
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
            windows.append(X[t-W+1:t+1]); labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(labels)

X_train, y_train = make_windows(TRAIN_UNITS)
X_test, y_test = make_windows(TEST_UNITS)
X_norm = X_train[y_train==0]
mx = X_norm.mean(axis=(0,1)); sx = X_norm.std(axis=(0,1))+1e-8
X_train_t = torch.tensor((X_norm-mx)/sx, dtype=torch.float32)
X_test_t = torch.tensor((X_test-mx)/sx, dtype=torch.float32)
# 采样
if len(X_train_t) > 5000:
    import random; random.seed(42)
    idx = random.sample(range(len(X_train_t)), 5000)
    X_train_t = X_train_t[idx]
log(f"=== {args.task} === Train:{len(X_train_t)} Test:{len(X_test_t)}")

def eval_scores(name, scores, y_true):
    thr = np.percentile(scores[y_true==0], 99)
    pred = (scores > thr).astype(int)
    pr = average_precision_score(y_true, scores); auc = roc_auc_score(y_true, scores)
    f1 = f1_score(y_true, pred, zero_division=0)
    prec = precision_score(y_true, pred, zero_division=0)
    rec = recall_score(y_true, pred, zero_division=0)
    fpr = float(np.mean(scores[y_true==0] > thr))
    score = (f1+pr+auc+prec+(1-fpr))/5
    log(f"  {name}: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    return {"method":name,"f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"score":round(score,4)}

if args.task == "lstm_ae" or args.task == "lstm_vae":
    # LSTM-AE / LSTM-VAE
    use_vae = (args.task == "lstm_vae")
    class LSTMModel(nn.Module):
        def __init__(self, use_vae=False):
            super().__init__()
            self.use_vae = use_vae
            self.enc = nn.LSTM(14, 64, batch_first=True)
            if use_vae:
                self.to_mu = nn.Linear(64, LATENT); self.to_lv = nn.Linear(64, LATENT)
                self.from_lat = nn.Linear(LATENT, 64)
            else:
                self.from_lat = nn.Linear(64, 64)
            self.dec = nn.LSTM(64, 14, batch_first=True)
        def forward(self, x):
            _, (h, _) = self.enc(x)  # h: (1, B, 64)
            if self.use_vae:
                mu = self.to_mu(h.squeeze(0)); lv = self.to_lv(h.squeeze(0))
                z = mu + torch.exp(0.5*lv)*torch.randn_like(lv)
                h0 = self.from_lat(z).unsqueeze(0)  # (1, B, 64)
            else:
                z = self.from_lat(h.squeeze(0))
                h0 = z.unsqueeze(0); mu = None; lv = None
            # 用h0作为dec的初始hidden state，零序列作为输入
            out, _ = self.dec(torch.zeros(x.shape[0], x.shape[1], 64, device=x.device), h0)
            return out, mu, lv
    model = LSTMModel(use_vae).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(X_train_t)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; xb = X_train_t[idx].cuda()
            xh, mu, lv = model(xb)
            loss = nn.functional.l1_loss(xh, xb)
            if use_vae and mu is not None:
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = loss + 0.001*kl
            opt.zero_grad(); loss.backward(); opt.step()
        if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(len(X_test_t)):
            xb = X_test_t[i:i+1].cuda()
            xh, _, _ = model(xb)
            scores.append(float(((xb-xh)**2).mean().item()))
    scores = np.array(scores)
    result = eval_scores(args.task, scores, y_test)
    with open(f"{OUT}/baseline_{args.task}_ncmapss.json","w") as f: json.dump(result,f,indent=2)

elif args.task == "moment":
    # MOMENT对比
    from momentfm import MOMENTPipeline
    log("Loading MOMENT...")
    moment_model = MOMENTPipeline.from_pretrained("/root/autodl-tmp/models/AutonLab/MOMENT-1-base", device_map="cuda")
    # 检查forward API
    import inspect
    sig = inspect.signature(moment_model.forward)
    log(f"MOMENT forward sig: {sig}")
    # 尝试调用
    test_x = torch.randn(2, 1, W).cuda()
    try:
        test_out = moment_model(test_x)
    except:
        try:
            test_mask = torch.ones(2, W).cuda()
            test_out = moment_model(test_x, input_mask=test_mask)
        except Exception as e:
            log(f"MOMENT forward error: {e}")
            # 直接用model
            if hasattr(moment_model, 'model'):
                moment_model = moment_model.model
                test_out = moment_model(test_x)
    if hasattr(test_out, 'last_hidden_state'):
        D_M = test_out.last_hidden_state.shape[-1]
    elif isinstance(test_out, tuple):
        D_M = test_out[0].shape[-1]
    else:
        D_M = test_out.shape[-1]
    log(f"MOMENT D_M={D_M}")
    moment_model.eval()
    # 用与Chronos-FRD相同的检测头
    class Head(nn.Module):
        def __init__(self, ns, dm, w, lat):
            super().__init__(); e=ns*dm
            self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
            self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w); self.ns=ns; self.dm=dm
        def forward(self, h):
            B=h.shape[0]//self.ns
            p=h.mean(1).reshape(B,self.ns,self.dm) if h.dim()==3 else h.reshape(B,self.ns,self.dm)
            f=p.reshape(B,-1); mu=self.to_mu(f); lv=self.to_lv(f)
            z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
            return self.re(self.fl(z).reshape(B,self.ns,self.dm)),mu,lv
    head = Head(N_S, D_M, W, LATENT).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    t0 = time.time()
    # 训练数据需要转成(N_S, W)格式
    train_ctx = [X_train_t[i].T for i in range(len(X_train_t))]  # (14, 60)
    for ep in range(EP):
        perm = np.random.permutation(len(train_ctx)); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_ctx[i] for i in idx]).cuda()  # (B, 14, 60)
            # MOMENT expects (batch, channel, length)
            flat = ctxs.reshape(B*N_S, 1, W)
            with torch.no_grad():
                try:
                    out = moment_model(flat)
                except:
                    mask = torch.ones(B*N_S, W).cuda()
                    out = moment_model(flat, input_mask=mask)
            h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
            h = h.mean(1).reshape(B, N_S, D_M)  # (B, 14, D_M)
            with torch.enable_grad():
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum((1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss = r + BETA*kl
                if torch.isnan(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP); opt.step()
        sch.step(); torch.cuda.empty_cache()
        if (ep+1)%25==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    head.eval()
    scores = []
    with torch.no_grad():
        for i in range(len(X_test_t)):
            x = X_test_t[i].T.cuda()  # (14, 60)
            flat = x.reshape(N_S, 1, W)
            try: out = moment_model(flat)
            except: out = moment_model(flat, input_mask=torch.ones(N_S, W).cuda())
            h = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]
            h = h.mean(1).reshape(1, N_S, D_M)
            xh, _, _ = head(h)
            scores.append(float(((x-xh)**2).mean().item()))
    scores = np.array(scores)
    result = eval_scores("MOMENT", scores, y_test)
    with open(f"{OUT}/baseline_moment_ncmapss.json","w") as f: json.dump(result,f,indent=2)

elif args.task == "norecon":
    # noRecon消融 — 用预测下一时间步替代重构
    sys.path.insert(0, "/root/autodl-tmp/code/src")
    from chronos import Chronos2Pipeline
    from chronos.chronos_bolt import InstanceNorm
    class IdentityNorm(nn.Module):
        def forward(self,x,ls=None):
            s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
        def inverse(self,x,ls): return x
    class PredHead(nn.Module):
        def __init__(self, ns, dm, lat):
            super().__init__(); e=ns*dm
            self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
            self.fl=nn.Linear(lat,e); self.pred=nn.Linear(dm,1); self.ns=ns; self.dm=dm
        def forward(self, h):
            B=h.shape[0]//self.ns
            p=h[:,:-2,:].mean(1).reshape(B,self.ns,self.dm); f=p.reshape(B,-1)
            mu=self.to_mu(f); lv=self.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
            h_dec=self.fl(z).reshape(B,self.ns,self.dm)
            pred=self.pred(h_dec).squeeze(-1)  # (B, ns) — 预测每个传感器的下一时间步
            return pred,mu,lv
    log("Loading Chronos-2...")
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    for nm,mod in list(pipe.model.named_modules()):
        if isinstance(mod,InstanceNorm):
            parts=nm.split('.'); parent=pipe.model
            for p in parts[:-1]: parent=getattr(parent,p)
            setattr(parent,parts[-1],IdentityNorm())
    pipe.model.train()
    # 训练数据转成(N_S, W)格式
    train_ctx = [X_train_t[i].T for i in range(len(X_train_t))]
    ctx0=train_ctx[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
    with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    N_S_a,_,D_M=h0.shape; log(f"N_S={N_S_a} D_M={D_M}")
    head=PredHead(N_S_a,D_M,LATENT).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_HEAD},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
    all_params=[p for g in opt.param_groups for p in g["params"]]
    t0=time.time()
    for ep in range(EP):
        perm=np.random.permutation(len(train_ctx)); pipe.model.train(); head.train()
        for bi in range(0,len(perm),BS):
            idx=perm[bi:bi+BS]; B=len(idx)
            ctxs=torch.stack([train_ctx[i] for i in idx]).cuda(); context=ctxs.reshape(B*N_S_a,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                pred,mu,lv=head(h)
                # 目标：每个传感器的最后一个时间步的值
                target=ctxs[:,:,-1]  # (B, N_S)
                loss=nn.functional.mse_loss(pred,target)
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean()
                loss=loss+BETA*kl
                if torch.isnan(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
                torch.nn.utils.clip_grad_norm_(all_params,GRAD_CLIP); opt.step()
        sch.step(); torch.cuda.empty_cache()
        if (ep+1)%25==0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    pipe.model.eval(); head.eval()
    scores=[]
    with torch.no_grad():
        for i in range(len(X_test_t)):
            x=X_test_t[i].T.cuda()
            h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
            pred,_,_=head(h)
            target=x[:,-1]  # 最后一个时间步
            scores.append(float(((pred-target)**2).mean().item()))
    scores=np.array(scores)
    thr=np.percentile(scores[y_test==0],99)
    pr=average_precision_score(y_test,scores); auc=roc_auc_score(y_test,scores)
    f1=f1_score(y_test,(scores>thr).astype(int),zero_division=0)
    prec=precision_score(y_test,(scores>thr).astype(int),zero_division=0)
    fpr=float(np.mean(scores[y_test==0]>thr))
    score=(f1+pr+auc+prec+(1-fpr))/5
    log(f"noRecon: F1={f1:.4f} PR={pr:.4f} AUC={auc:.4f} SCORE={score:.4f}")
    result={"mode":"noRecon","f1":round(f1,4),"pr_auc":round(pr,4),"auc":round(auc,4),"score":round(score,4)}
    with open(f"{OUT}/ablation_noRecon.json","w") as f: json.dump(result,f,indent=2)

log("Done.")
