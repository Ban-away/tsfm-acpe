# -*- coding: utf-8 -*-
"""C-MAPSS FD001检测延迟v3：用与原始实验相同的random window split。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, pandas as pd, random
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
OUT = "/root/autodl-tmp/logs_results"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=60; EP=50; BS=32; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0

data = []
with open('/root/autodl-tmp/data/C-MAPSS/train_FD001.txt') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            data.append([int(parts[0]), int(parts[1])] + [float(x) for x in parts[5:26]])
df = pd.DataFrame(data, columns=['eng', 'cycle'] + ['s%d' % i for i in range(21)])

sensor_cols = ['s%d' % i for i in range(21)]
N_S = 14
X_all = df[sensor_cols].values.astype(np.float32)
var = np.var(X_all, axis=0)
top_idx = np.argsort(var)[-N_S:]
top_sensors = [sensor_cols[i] for i in sorted(top_idx)]

# 与原始实验相同：所有发动机的后30%标退化，random split窗口
all_windows = []; all_labels = []; all_engs = []; all_cycles = []
for eng in sorted(df['eng'].unique()):
    ud = df[df['eng'] == eng].reset_index(drop=True)
    X = ud[top_sensors].values.astype(np.float32)
    n = len(X)
    y = np.zeros(n); y[int(n*0.7):] = 1
    for t in range(W-1, n, STR):
        all_windows.append(X[t-W+1:t+1].T)
        all_labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
        all_engs.append(eng)
        all_cycles.append(t - W + 1)

all_windows = np.array(all_windows); all_labels = np.array(all_labels)
log("Windows: %d, normal=%d, anomaly=%d" % (len(all_windows), (all_labels==0).sum(), (all_labels==1).sum()))

mx = all_windows[all_labels==0].mean(axis=(0,2)); sx = all_windows[all_labels==0].std(axis=(0,2))+1e-8
norm_windows = (all_windows - mx[:,None]) / sx[:,None]

# Random split（与原始实验相同）
np.random.seed(42)
idx = np.random.permutation(len(norm_windows))
n_train = int(len(idx)*0.6); n_val = int(len(idx)*0.2)
train_idx = [i for i in idx[:n_train] if all_labels[i]==0]
val_idx = [i for i in idx[n_train:n_train+n_val] if all_labels[i]==0]
test_idx = list(idx[n_train+n_val:])

train_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in train_idx]
val_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in val_idx]
log("Train:%d Val:%d Test:%d" % (len(train_t), len(val_t), len(test_idx)))

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IdentityNorm(nn.Module):
    def forward(self,x,ls=None):
        s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x
class Head(nn.Module):
    def __init__(self,ns,dm,w,lat):
        super().__init__(); e=ns*dm; self.to_mu=nn.Linear(e,lat); self.to_lv=nn.Linear(e,lat)
        self.fl=nn.Linear(lat,e); self.re=nn.Linear(dm,w); self.ns=ns; self.dm=dm
    def forward(self,h):
        B=h.shape[0]//self.ns; p=h[:,:-2,:].mean(1).reshape(B,self.ns,self.dm); f=p.reshape(B,-1)
        mu=self.to_mu(f); lv=self.to_lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        return self.re(self.fl(z).reshape(B,self.ns,self.dm)),mu,lv

log("Loading Chronos-2...")
pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.'); parent=pipe.model
        for p in parts[:-1]: parent=getattr(parent,p)
        setattr(parent,parts[-1],IdentityNorm())
pipe.model.train()
ctx0=train_t[0].cuda(); gid0=torch.zeros(N_S,dtype=torch.long).cuda()
with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S_a,_,D_M=h0.shape; log("N_S=%d D_M=%d" % (N_S_a, D_M))
head=Head(N_S_a,D_M,W,LATENT).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
all_params=[p for g in opt.param_groups for p in g["params"]]
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_t)); pipe.model.train(); head.train()
    for bi in range(0,len(perm),BS):
        idx_p=perm[bi:bi+BS]; B=len(idx_p)
        ctxs=torch.stack([train_t[i] for i in idx_p]).cuda(); context=ctxs.reshape(B*N_S_a,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S_a)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h); r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BETA*kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params,GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1)%25==0: log("Ep %d: %.4f (%ds)" % (ep+1, loss.item(), time.time()-t0))
pipe.model.eval(); head.eval()

vs=[]
with torch.no_grad():
    for i in range(len(val_t)):
        x=val_t[i].cuda()
        h=pipe.model.encode(context=x,group_ids=torch.zeros(N_S_a,dtype=torch.long).cuda())[0].last_hidden_state
        xh,_,_=head(h); vs.append(float(((x-xh)**2).mean().item()))
vs=np.nan_to_num(vs); thr=np.percentile(vs,99)
log("Threshold(P99): %.6f" % thr)

# 对所有测试窗口计算分数
log("\nComputing test scores...")
test_scores = {}
with torch.no_grad():
    for i in test_idx:
        x = torch.tensor(norm_windows[i], dtype=torch.float32).cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        score = float(((x-xh)**2).mean().item())
        eng = all_engs[i]; cyc = all_cycles[i]
        if eng not in test_scores: test_scores[eng] = []
        test_scores[eng].append((cyc, score))

# 检测延迟：每个发动机，从dep_start开始找首个超过阈值的窗口
delay_results = {}
log("\n=== 检测延迟(random split) ===")
for eng in sorted(test_scores.keys()):
    scores = test_scores[eng]
    scores.sort(key=lambda x: x[0])  # 按cycle排序
    
    ud = df[df['eng'] == eng]
    n = len(ud)
    dep_start = int(n * 0.7)
    
    for k in [1, 3, 5]:
        # 找k个连续超阈值的窗口
        over_thr = [(cyc, s > thr) for cyc, s in scores]
        first_alarm = None
        count = 0
        for cyc, is_over in over_thr:
            if is_over:
                count += 1
                if count >= k:
                    first_alarm = cyc
                    break
            else:
                count = 0
        
        if first_alarm is not None:
            delay = dep_start - first_alarm
            delay_results["eng%d_k%d" % (eng, k)] = {"delay": int(delay), "alarm": True, "dep_start": dep_start, "first_alarm": int(first_alarm)}
        else:
            delay_results["eng%d_k%d" % (eng, k)] = {"delay": None, "alarm": False, "dep_start": dep_start}
    
    k1 = delay_results.get("eng%d_k1" % eng, {})
    log("  Engine %d: dep=%d, k1_delay=%s alarm=%s" % (eng, dep_start, k1.get('delay'), k1.get('alarm')))

# 汇总
alarmed = [v['delay'] for k, v in delay_results.items() if k.endswith('_k1') and v['alarm']]
if alarmed:
    log("\nk1: %d/%d engines alarmed, mean delay=%.0f" % (len(alarmed), len([k for k in delay_results if k.endswith('_k1')]), np.mean(alarmed)))
for kn in ['k3', 'k5']:
    a = [v['delay'] for k, v in delay_results.items() if k.endswith('_'+kn) and v['alarm']]
    total = len([k for k in delay_results if k.endswith('_'+kn)])
    log("%s: %d/%d alarmed" % (kn, len(a), total))

with open("%s/detection_delay_cmapss_v3.json" % OUT, "w") as f: json.dump(delay_results, f, indent=2)
log("Saved: detection_delay_cmapss_v3.json")
log("DONE")
