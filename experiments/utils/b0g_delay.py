# -*- coding: utf-8 -*-
"""B0g检测延迟：训练C0→评测时保存每个窗口分数→计算k=1/2/3/5延迟。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/detection_delay.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
W=60;STR=60;EP=300;BS=64;LATENT=64;BETA=0.001;WD=0.001
LR_ENC=1e-3;LR_HEAD=5e-3;GRAD_CLIP=1.0;LOSS_TYPE="mae"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s=x.shape
        return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self,ns,dm,win,lat,cond_dim):
        super().__init__()
        enc_dim=ns*dm
        self.to_mu=nn.Linear(enc_dim,lat);self.to_logvar=nn.Linear(enc_dim,lat)
        self.film=nn.Linear(cond_dim,lat*2)
        self.from_latent=nn.Linear(lat,enc_dim);self.recon=nn.Linear(dm,win)
        self.ns=ns;self.dm=dm
    def forward(self,h,cond):
        B=h.shape[0]//self.ns
        pooled=h[:,:-2,:].mean(dim=1).reshape(B,self.ns,self.dm)
        flat=pooled.reshape(B,-1)
        mu=self.to_mu(flat);lv=self.to_logvar(flat)
        z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        g,b=self.film(cond).chunk(2,dim=-1);z=z*(1+g)+b
        h_dec=self.from_latent(z).reshape(B,self.ns,self.dm)
        return self.recon(h_dec),mu,lv

# 数据
all_X=[];all_W=[];train_all=[];val_all=[]
for u in tu:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    all_X.append(X);all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    uw=[]
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: uw.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
    n_val=max(1,int(len(uw)*0.2))
    val_all.extend(uw[:n_val]);train_all.extend(uw[n_val:])
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
train_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in train_all]
val_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in val_all]
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"X":X,"Wm":Wm,"wt":wt,"t_s":t_s}
N_S=N_CH
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

# 训练
torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
for nm,mod in list(pipe.model.named_modules()):
    if isinstance(mod,InstanceNorm):
        parts=nm.split('.');parent=pipe.model
        for p in parts[:-1]:parent=getattr(parent,p)
        setattr(parent,parts[-1],IdentityNorm())
pipe.model.train()
ud0=adapter.load_unit(2)
ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
with torch.enable_grad():
    h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
N_S,_,D_M=h0.shape
head=UnifiedHead(N_S,D_M,W,LATENT,N_W).cuda()
opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}],weight_decay=WD)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EP)
t0=time.time()
for ep in range(EP):
    perm=np.random.permutation(len(train_tensors))
    pipe.model.train();head.train()
    for bi in range(0,len(perm),BS):
        idx=perm[bi:bi+BS];B=len(idx)
        ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context=ctxs.reshape(B*N_S,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
        with torch.enable_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,mu,lv=head(h,conds)
            r=nn.functional.l1_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
            kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
            loss=r+BETA*kl;opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),GRAD_CLIP);opt.step()
    sch.step()
    if (ep+1)%50==0: log(f"Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测：保存每个窗口分数序列
pipe.model.eval();head.eval()
score_fn=lambda sq:sq.mean(axis=2).max(axis=1)

# 验证集阈值
val_sq_list=[]
with torch.no_grad():
    for bi in range(0,len(val_tensors),32):
        idx=list(range(bi,min(bi+32,len(val_tensors))));B=len(idx)
        ctxs=torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds=torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context=ctxs.reshape(B*N_S,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
        h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
        xh,_,_=head(h,conds);sq=(ctxs-xh)**2
        val_sq_list.append(sq.cpu().numpy())
val_sq=np.concatenate(val_sq_list)
val_scores=score_fn(val_sq)
thr=np.percentile(val_scores,99)  # C0最优max_P99
log(f"阈值=max_P99={thr:.6f}")

# 测试集：保存每个窗口分数的时间序列
unit_scores={}
for u in TEST:
    td=test_data[u];X,Wm=td["X"],td["Wm"];wt=td["wt"];t_s=td["t_s"]
    sc_list=[]
    for bi in range(0,len(wt),32):
        wb=wt[bi:bi+32];B=len(wb)
        ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        context=ctxs.reshape(B*N_S,W)
        gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
        with torch.no_grad():
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            sc_list.append(score_fn(sq.cpu().numpy()))
    scores=np.concatenate(sc_list)[:len(wt)]
    unit_scores[u]={"scores":scores.tolist(),"wt":wt.tolist(),"t_s":int(t_s)}
    log(f"  u{u}: {len(scores)}窗, onset={t_s}, 分数范围=[{scores.min():.4f},{scores.max():.4f}]")

del pipe,head;torch.cuda.empty_cache()

# 计算k=1/2/3/5检测延迟
log(f"\n=== 检测延迟（阈值={thr:.6f}）===")
delay_results={}
for k in [1,2,3,5]:
    log(f"\n--- k={k}（连续{k}窗超阈值告警）---")
    delays=[]
    for u in TEST:
        us=unit_scores[u]
        scores=np.array(us["scores"])
        wt=np.array(us["wt"])
        t_s=us["t_s"]
        # 找首次连续k个窗口>阈值
        above=scores>thr
        alert_t=None
        count=0
        for i in range(len(above)):
            if above[i]:
                count+=1
                if count>=k:
                    alert_t=wt[i-k+1]  # 连续k个的起始窗口
                    break
            else:
                count=0
        if alert_t is not None:
            delay=t_s-alert_t  # 正=提前检测
            delays.append(delay)
            log(f"  u{u}: alert={alert_t}, onset={t_s}, delay={delay}步({'提前' if delay>0 else '延迟'})")
        else:
            delays.append(None)
            log(f"  u{u}: 未告警")
    valid=[d for d in delays if d is not None]
    n_alert=len(valid)
    log(f"  k={k}: {n_alert}/4机组告警, 平均延迟={np.mean(valid):.0f}步" if valid else f"  k={k}: 0/4告警")
    delay_results[f"k={k}"]={"delays":delays,"n_alert":n_alert,
        "mean_delay":float(np.mean(valid)) if valid else None,
        "all_alert":n_alert==4}

with open(RESULTS_FILE,"w") as f: json.dump({"threshold":float(thr),"delays":delay_results,
    "unit_scores":{str(k):v for k,v in unit_scores.items()}},f,indent=2,default=str)
log(f"\n结果已保存: {RESULTS_FILE}")
log("DONE")
