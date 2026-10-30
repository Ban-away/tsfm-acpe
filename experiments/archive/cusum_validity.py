# -*- coding: utf-8 -*-
"""|CUSUM| 有效性验证：是否是时间代理？

验证1: 纯健康段 |CUSUM| 变化率（健康前半 vs 后半）
验证2: 时间趋势 AUC（窗口序号作分数）
验证3: 原始 vs |CUSUM| AUC 对比
"""
import torch,torch.nn as nn,numpy as np,sys,io,os,json,random
import h5py,pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding="utf-8",errors="replace")
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"/root/autodl-tmp/pilot/repo/src")
def log(m): print(m,flush=True)
W=90;STR=60;EP=50;BS=64;LA=64;BE=0.001
RES="/root/autodl-tmp/pilot/repo/runs/full_validation"
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
cfg=load_config(None,{"data.kind":"ncmapss","data.path":"/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5","data.dataset":"DS02"})
adapter=get_adapter(cfg); N_CH=len(adapter.var_names()[0])
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18]; TEST=[11,14,15,20]
all_X=[]; all_W=[]; td=[]
for u in tu:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]; all_X.append(X); all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3: td.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
ax=np.concatenate(all_X); mx=ax.mean(0); sx=ax.std(0)+1e-6
aw=np.concatenate(all_W); mw=aw.mean(0); sw=aw.std(0)+1e-6
tt=[]
for xw,ww in td:
    xn=(xw-mx)/sx; wn=(ww-mw)/sw
    tt.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))

class iVAE(nn.Module):
    def __init__(s,nc,win,dm=128,nh=4,nl=3,la=64,dr=0.1,uf=True,cd=4):
        super().__init__(); s.nc=nc; s.dm=dm; s.uf=uf
        s.ve=nn.Linear(win,dm); s.pe=nn.Parameter(torch.randn(1,nc,dm)*0.02)
        el=nn.TransformerEncoderLayer(dm,nh,256,dr,batch_first=True)
        s.enc=nn.TransformerEncoder(el,nl); ed=nc*dm
        s.mu=nn.Linear(ed,la); s.lv=nn.Linear(ed,la)
        if uf: s.fi=nn.Linear(cd,la*2)
        s.fl=nn.Linear(la,ed); s.rc=nn.Linear(dm,win)
    def forward(s,x,c=None):
        B=x.shape[0]; h=s.ve(x)+s.pe; h=s.enc(h).reshape(B,-1)
        mu=s.mu(h); lv=s.lv(h); z=mu+torch.exp(0.5*lv)*torch.randn_like(lv)
        if s.uf and c is not None: g,b=s.fi(c).chunk(2,-1); z=z*(1+g)+b
        return s.rc(s.fl(z).reshape(B,s.nc,s.dm)),mu,lv

torch.manual_seed(42); np.random.seed(42); random.seed(42)
m=iVAE(N_CH,W,uf=True,cd=4).cuda()
o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=EP)
log("训练 iTrans-VAE+FiLM...")
for ep in range(EP):
    p=np.random.permutation(len(tt)); m.train()
    for bi in range(0,len(p),BS):
        idx=p[bi:bi+BS]; bx=torch.stack([tt[i][0] for i in idx]).cuda(); bw=torch.stack([tt[i][1] for i in idx]).cuda()
        xh,mu,lv=m(bx,bw); r=nn.functional.mse_loss(xh,bx,reduction='none').sum((1,2)).mean()
        kl=-0.5*(1+lv-mu**2-lv.exp()).sum(1).mean(); loss=r+BE*kl; o.zero_grad(); loss.backward(); o.step()
    sch.step()
m.eval()

def get_errors(X, Wm, mx, sx, mw, sw):
    """计算逐窗口重构误差"""
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    am=[]
    for bi in range(0,len(wt),BS):
        wb=wt[bi:bi+BS]
        ctx=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
        con=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
        with torch.no_grad():
            xh,_,_=m(ctx,con); sq=(ctx-xh)**2; am.extend(sq.mean(2).max(1).values.cpu().numpy())
    return wt, np.nan_to_num(np.array(am[:len(wt)]))

def compute_cusum(errors, healthy_mean):
    """计算 |CUSUM|"""
    cusum=np.cumsum(errors-healthy_mean)
    return np.abs(cusum)

# ============================================================
log("\n=== 验证1: 纯健康段 |CUSUM| 变化率 ===")
log("逻辑: 健康段前半 vs 后半的|CUSUM|，如果后半>>前半→时间代理")

healthy_cusum_ratios=[]
for u in tu:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    # 只取健康段（cyc<3）
    healthy_mask=np.zeros(len(cyc),dtype=bool)
    for i,c in enumerate(cyc):
        if c<3: healthy_mask[i]=True
    if healthy_mask.sum()<W*2: continue
    X_h=X[healthy_mask]; Wm_h=Wm[healthy_mask]
    wt,am=get_errors(X_h,Wm_h,mx,sx,mw,sw)
    if len(am)<10: continue
    hm=am.mean()
    abs_c=compute_cusum(am,hm)
    mid=len(abs_c)//2
    front_mean=abs_c[:mid].mean()
    back_mean=abs_c[mid:].mean()
    ratio=back_mean/(front_mean+1e-8)
    healthy_cusum_ratios.append(ratio)
    log(f"  u{u}: 健康段{len(am)}窗, 前半|CUSUM|={front_mean:.4f}, 后半|CUSUM|={back_mean:.4f}, 比值={ratio:.2f}")

avg_ratio=np.mean(healthy_cusum_ratios)
log(f"\n  健康段前后比值的均值: {avg_ratio:.2f}")
if avg_ratio<2.0:
    log("  ✅ 健康段后半|CUSUM|未显著上升 → |CUSUM|不是时间代理")
else:
    log(f"  ⚠️ 健康段后半|CUSUM|上升{avg_ratio:.1f}倍 → 可能是时间代理")

# ============================================================
log("\n=== 验证2: 时间趋势 AUC（窗口序号作分数）===")
log("逻辑: 如果纯时间序号AUC≈|CUSUM|AUC→|CUSUM|只是时间代理")

time_aucs=[]; cusum_aucs=[]; raw_aucs=[]
for u in TEST:
    ud=adapter.load_unit(u); X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt,am=get_errors(X,Wm,mx,sx,mw,sw)
    lab=label_row(labels_df,u); t_s=int(lab.t_s_row)-ud["first_row"]
    y=(wt+1)>=t_s; yl=(wt+1)>=(t_s+0.5*(len(X)-t_s))
    def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
    
    # 原始误差 AUC
    raw_full=sa(y,am); raw_late=sa(yl,am)
    
    # |CUSUM| AUC
    hm=am[y==False].mean() if (y==False).any() else am.mean()
    abs_c=compute_cusum(am,hm)
    cusum_full=sa(y,abs_c); cusum_late=sa(yl,abs_c)
    
    # 时间序号 AUC（纯时间趋势）
    time_idx=np.arange(len(wt))
    time_full=sa(y,time_idx); time_late=sa(yl,time_idx)
    
    time_aucs.append(time_full); cusum_aucs.append(cusum_full); raw_aucs.append(raw_full)
    log(f"  u{u}: 原始={raw_full:.4f} |CUSUM|={cusum_full:.4f} 时间序号={time_full:.4f}")

avg_time=np.mean(time_aucs); avg_cusum=np.mean(cusum_aucs); avg_raw=np.mean(raw_aucs)
log(f"\n  均值: 原始={avg_raw:.4f} |CUSUM|={avg_cusum:.4f} 时间序号={avg_time:.4f}")
log(f"  |CUSUM| - 时间序号 = {avg_cusum-avg_time:+.4f}")
if avg_cusum-avg_time>0.05:
    log("  ✅ |CUSUM|显著优于纯时间趋势 → |CUSUM|提供了额外信息")
elif avg_cusum-avg_time>-0.05:
    log("  ⚠️ |CUSUM|≈时间趋势 → 可能是时间代理")
else:
    log("  ❌ |CUSUM|<时间趋势 → |CUSUM|无效")

# ============================================================
log("\n=== 验证3: 原始 vs |CUSUM| AUC 对比 ===")
log("逻辑: |CUSUM|应该>原始（提供额外信息）")
log(f"  原始均值: {avg_raw:.4f}")
log(f"  |CUSUM|均值: {avg_cusum:.4f}")
log(f"  差值: {avg_cusum-avg_raw:+.4f}")
if avg_cusum>avg_raw:
    log("  ✅ |CUSUM| > 原始 → 趋势放大有效")
else:
    log("  ⚠️ |CUSUM| ≤ 原始 → 趋势放大无效")

# ============================================================
log("\n=== 最终判决 ===")
v1_pass=avg_ratio<2.0  # 健康段不上升
v2_pass=avg_cusum-avg_time>0.05  # 优于纯时间
v3_pass=avg_cusum>avg_raw  # 优于原始

log(f"  验证1（健康段不上升）: {'✅ PASS' if v1_pass else '❌ FAIL'} (比值={avg_ratio:.2f})")
log(f"  验证2（优于纯时间）: {'✅ PASS' if v2_pass else '❌ FAIL'} (差值={avg_cusum-avg_time:+.4f})")
log(f"  验证3（优于原始）: {'✅ PASS' if v3_pass else '❌ FAIL'} (差值={avg_cusum-avg_raw:+.4f})")

if v1_pass and v2_pass and v3_pass:
    log("\n  🏆 |CUSUM| 有效性验证全部通过 → 不是时间代理，是真正的趋势放大")
elif v1_pass and v3_pass:
    log("\n  ⚠️ |CUSUM|在健康段不上升+优于原始，但与时间趋势差距小 → 部分有效")
else:
    log("\n  ❌ |CUSUM|验证失败 → 可能是时间代理，需要撤回")

with open(f"{RES}/cusum_validity_check.json","w") as f:
    json.dump({"v1_healthy_ratio":float(avg_ratio),"v1_pass":bool(v1_pass),
               "v2_time_auc":float(avg_time),"v2_cusum_auc":float(avg_cusum),"v2_pass":bool(v2_pass),
               "v3_raw_auc":float(avg_raw),"v3_cusum_auc":float(avg_cusum),"v3_pass":bool(v3_pass),
               "all_pass":bool(v1_pass and v2_pass and v3_pass)},f,indent=2)
log("DONE")
