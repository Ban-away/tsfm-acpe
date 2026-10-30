# -*- coding: utf-8 -*-
"""Chronos 消融多种子：B/C/D × seed=123（50ep）。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
def log(msg):
    print(msg, flush=True)
    with open("/tmp/ablation_multi.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")
def set_seed(s):
    torch.manual_seed(s); torch.cuda.manual_seed_all(s); np.random.seed(s); random.seed(s)
    torch.backends.cudnn.deterministic = True
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
DS02="/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL="/root/autodl-tmp/models/amazon/chronos-2"
W=90;STRIDE=60;N_CYC=3;EPOCHS=50;BS=64;LAT=64;BETA=0.001;WD=0.1;DROP=0.2
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
cfg=load_config(None,{"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0]); N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; all_X=[]; all_W=[]; td=[]
for u in tu:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]; all_X.append(X); all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STRIDE)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<N_CYC: td.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate(all_W); mw=aw.mean(0); sw=aw.std(0)+1e-6
tt=[]
for xw,ww in td:
    xn=(xw-mx)/sx; wn=(ww-mw)/sw
    tt.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
TEST=[11,14,15,20]
class IN(nn.Module):
    def forward(s,x,ls=None):
        z=x.shape; return x,(torch.zeros(*z[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*z[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(s,x,ls): return x
class Head(nn.Module):
    def __init__(s,ns,dm,win,lat,cd,dr,uv=True,uf=True):
        super().__init__(); s.uv=uv; s.uf=uf; ed=ns*dm
        s.mu=nn.Linear(ed,lat); s.lv=nn.Linear(ed,lat)
        if uf: s.fi=nn.Linear(cd,lat*2)
        s.fl=nn.Linear(lat,ed); s.rc=nn.Linear(dm,win); s.ns=ns; s.dm=dm
    def forward(s,h,c=None):
        B=h.shape[0]//s.ns; p=h[:,:-2,:].mean(1).reshape(B,s.ns,s.dm); f=p.reshape(B,-1)
        mu=s.mu(f); lv=s.lv(f); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if s.uf and c is not None: g,b=s.fi(c).chunk(2,-1); z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.ns,s.dm)),mu,lv,z
NS=N_CH
def run(eid,seed,ri,uv,uf,tag):
    global NS
    log(f"\n--- {eid}: {tag} (seed={seed}) ---"); set_seed(seed)
    pipe=Chronos2Pipeline.from_pretrained(MODEL,device_map="cuda")
    if ri:
        for nm,mod in list(pipe.model.named_modules()):
            if isinstance(mod,InstanceNorm):
                parts=nm.split('.');parent=pipe.model
                for p in parts[:-1]: parent=getattr(parent,p)
                setattr(parent,parts[-1],IN())
    pipe.model.train()
    ud0=adapter.load_unit(2); ctx0=torch.tensor(((ud0["X"][:W]-mx)/sx).T,dtype=torch.float32).cuda()
    gid0=torch.zeros(N_CH,dtype=torch.long).cuda()
    with torch.enable_grad(): h0=pipe.model.encode(context=ctx0,group_ids=gid0)[0].last_hidden_state
    NS,_,DM=h0.shape
    head=Head(NS,DM,W,LAT,N_W,DROP,uv,uf).cuda()
    opt=torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":5e-4},{"params":head.parameters(),"lr":1e-3}],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    t0=time.time()
    for ep in range(EPOCHS):
        p=np.random.permutation(len(tt)); pipe.model.train(); head.train()
        for bi in range(0,len(p),BS):
            idx=p[bi:bi+BS]; B=len(idx)
            ctxs=torch.stack([tt[i][0] for i in idx]).cuda()
            conds=torch.stack([tt[i][1] for i in idx]).cuda() if uf else None
            context=ctxs.reshape(B*NS,W); gid=torch.repeat_interleave(torch.arange(B,device="cuda"),NS)
            with torch.enable_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,mz,lz,z=head(h,conds)
                r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum((1,2)).mean()
                kl=-0.5*(1+lz-mz**2-lz.exp()).sum(1).mean() if uv else torch.tensor(0)
                loss=r+BETA*kl; opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),1.0); opt.step()
        sch.step()
        if (ep+1)%10==0: log(f"  Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")
    pipe.model.eval(); head.eval()
    ll=[]; fl=[]; res={}
    for u in TEST:
        ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=window_ends(X.shape[0],W,1,STRIDE); am=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32]; B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda() if uf else None
            context=ctxs.reshape(B*NS,W); gid=torch.repeat_interleave(torch.arange(B,device="cuda"),NS)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_,_=head(h,conds); sq=(ctxs-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
        am=np.array(am[:len(wt)])
        lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
        y=(wt+1)>=t_s; yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r={"late_max":sa(yl,am),"full_max":sa(y,am)}; res[str(u)]=r
        if not np.isnan(r["late_max"]): ll.append(r["late_max"])
        if not np.isnan(r["full_max"]): fl.append(r["full_max"])
    s={"late_max":np.mean(ll),"full_max":np.mean(fl)}
    log(f"  [{tag}] late={s['late_max']:.4f} full={s['full_max']:.4f}")
    cfg_out={"exp_id":eid,"seed":seed,"remove_in":ri,"use_vae":uv,"use_film":uf}
    with open(f"{RES}/{eid}.json","w") as f: json.dump({"config":cfg_out,"results":{"per_unit":res,"summary":s}},f,indent=2,default=str)
    del pipe,head; torch.cuda.empty_cache()
    return s
log("=== 消融多种子 seed=123 ===")
for eid,ri,uv,uf,tag in [("B_ablation_restoreIN_s123",False,True,True,"恢复IN s123"),
    ("C_ablation_noVAE_s123",True,False,True,"去VAE s123"),
    ("D_ablation_noFiLM_s123",True,True,False,"去FiLM s123")]:
    try: run(eid,123,ri,uv,uf,tag)
    except Exception as e: log(f"  ❌ {eid}: {e}"); import traceback; traceback.print_exc()
log("\n=== 消融多种子对比 ===")
log(f"{'配置':<25} {'s42':<10} {'s123':<10} {'差值':<10}")
log("-"*45)
import json as j
for eid,s42,s123 in [("B","B_ablation_restoreIN","B_ablation_restoreIN_s123"),
    ("C","C_ablation_noVAE","C_ablation_noVAE_s123"),
    ("D","D_ablation_noFiLM","D_ablation_noFiLM_s123")]:
    try:
        with open(f"{RES}/{s42}.json") as f: v42=j.load(f)["results"]["summary"]["late_max"]
        with open(f"{RES}/{s123}.json") as f: v123=j.load(f)["results"]["summary"]["late_max"]
        log(f"  {eid:<23} {v42:<10.4f} {v123:<10.4f} {v123-v42:<+10.4f}")
    except: log(f"  {eid}: 数据缺失")
log("DONE")
