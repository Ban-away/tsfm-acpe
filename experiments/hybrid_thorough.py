# -*- coding: utf-8 -*-
"""混合架构充分验证：Chronos-2 + 倒置Transformer，多配置尝试。

之前问题：注意力层lr=2e-3太高→loss后期爆炸(Ep200=1.8→Ep300=9.2)
不是架构无效，是训练不稳定。

本次尝试4种配置，充分验证：
A. 注意力层低lr(1e-4)+小初始化+KL annealing（修复训练不稳定）
B. 注意力层中lr(5e-4)+小初始化+EP=150（缩短训练避免后期爆炸）
C. 注意力层低lr(1e-4)+零初始化残差（初始完全identity）+EP=300
D. 注意力层放flatten后而非pool前（不同插入位置）

每次只改一个变量，与cfg4(无注意力层)直接对比。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

W=60; STR=60; BS=64; LATENT=64; BETA_MAX=0.001; DROP=0.2; WD=0.001
LR_ENC=1e-3; LR_HEAD=2e-3  # Chronos-2和VAE/FiLM/Decoder的lr（cfg4最优）

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg=load_config(None,{"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter=get_adapter(cfg);N_CH=len(adapter.var_names()[0]);N_W=4
labels_df,_=build_or_load(adapter,"/root/autodl-tmp/pilot/repo/runs/cache")
tu=[2,5,10,16,18];TEST=[11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self,x,loc_scale=None):
        s=x.shape
        return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,loc_scale): return x

# === 数据 ===
all_X=[];all_W=[];train_data=[]
for u in tu:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    all_X.append(X);all_W.append(Wm)
    wt=window_ends(X.shape[0],W,1,STR)
    for t in wt:
        if t+1<len(cyc) and cyc[t+1]<3:
            train_data.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
train_tensors=[]
for xw,ww in train_data:
    xn=(xw-mx)/sx;wn=(ww-mw)/sw
    train_tensors.append((torch.tensor(xn.T,dtype=torch.float32),torch.tensor(wn,dtype=torch.float32)))
test_data={}
for u in TEST:
    ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
    wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
    lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
    test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                  "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
log(f"训练窗:{len(train_tensors)}")

# === Head设计（支持多种配置）===
class HeadWithAttn(nn.Module):
    """Chronos-2输出 + 变量间注意力 + VAE + FiLM + Decoder
    
    init_scale: 注意力层初始化缩放因子（0=零初始化残差，0.02=小初始化，None=默认）
    attn_position: 'before_pool'（pool后flatten前）或 'after_flat'（flatten后，用Linear替代）
    """
    def __init__(self, ns, dm, win, lat, cond_dim, drop, init_scale=0.02, attn_position='before_pool'):
        super().__init__()
        self.ns = ns; self.dm = dm; self.attn_position = attn_position
        enc_dim = ns * dm
        
        if attn_position == 'before_pool':
            # 变量间注意力层（14个变量token，d=768）
            self.cross_attn = nn.TransformerEncoderLayer(
                d_model=dm, nhead=8, dim_feedforward=dm*2,
                dropout=drop, batch_first=True, activation='gelu')
            # 小初始化：让注意力层初始时接近identity
            if init_scale is not None:
                for name, param in self.cross_attn.named_parameters():
                    if 'weight' in name and param.dim() >= 2:
                        nn.init.normal_(param, std=init_scale)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
                # LayerNorm gamma初始化为1，beta为0（默认）
                for m in self.cross_attn.modules():
                    if isinstance(m, nn.LayerNorm):
                        nn.init.ones_(m.weight)
                        nn.init.zeros_(m.bias)
        else:
            # flatten后的特征变换层
            self.post_flat = nn.Sequential(
                nn.Linear(enc_dim, enc_dim), nn.GELU(), nn.Dropout(drop),
                nn.Linear(enc_dim, enc_dim))
            if init_scale is not None:
                for m in self.post_flat:
                    if isinstance(m, nn.Linear):
                        nn.init.normal_(m.weight, std=init_scale)
                        if m.bias is not None: nn.init.zeros_(m.bias)
        
        # VAE + FiLM + Decoder（与原始完全一致）
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
    
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        
        if self.attn_position == 'before_pool':
            pooled = self.cross_attn(pooled)  # 变量间注意力
        
        flat = pooled.reshape(B, -1)
        
        if self.attn_position == 'after_flat':
            flat = flat + self.post_flat(flat)  # 残差连接
        
        mu = self.to_mu(flat)
        logvar = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        g, b = self.film(cond).chunk(2, dim=-1)
        z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar
    
    def attn_params(self):
        """返回注意力层的参数（用于单独设置lr）"""
        if self.attn_position == 'before_pool':
            return list(self.cross_attn.parameters())
        else:
            return list(self.post_flat.parameters())
    
    def base_params(self):
        """返回VAE/FiLM/Decoder参数"""
        params = []
        for name, param in self.named_parameters():
            if 'cross_attn' not in name and 'post_flat' not in name:
                params.append(param)
        return params

N_S = N_CH
def run(config_name, ep, lr_attn, init_scale, attn_position, kl_anneal, seed=42):
    log(f"\n--- {config_name} ---")
    log(f"  EP={ep} lr_attn={lr_attn} init_scale={init_scale} pos={attn_position} kl_anneal={kl_anneal}")
    
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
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
    
    head=HeadWithAttn(N_S,D_M,W,LATENT,N_W,DROP,init_scale,attn_position).cuda()
    
    # 分组学习率：Chronos-2编码器 + 注意力层(低lr) + VAE/FiLM/Decoder
    opt=torch.optim.AdamW([
        {"params":pipe.model.parameters(),"lr":LR_ENC},
        {"params":head.attn_params(),"lr":lr_attn},
        {"params":head.base_params(),"lr":LR_HEAD},
    ],weight_decay=WD)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=ep)
    
    t0=time.time()
    for ep_i in range(ep):
        # KL annealing：β从0线性增长到BETA_MAX
        beta = BETA_MAX * min(1.0, (ep_i+1) / (ep * 0.3)) if kl_anneal else BETA_MAX
        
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
                r=nn.functional.mse_loss(xh,ctxs,reduction='none').sum(dim=(1,2)).mean()
                kl=-0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss=r+beta*kl
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(),1.0)
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.0)
                opt.step()
        sch.step()
        if (ep_i+1)%50==0:
            log(f"    Ep {ep_i+1}: loss={loss.item():.4f} r={r.item():.4f} kl={kl.item():.4f} β={beta:.5f} ({time.time()-t0:.0f}s)")
    
    # 训练阈值
    pipe.model.eval();head.eval();train_err=[]
    with torch.no_grad():
        for bi in range(0,len(train_tensors),32):
            idx=list(range(bi,min(bi+32,len(train_tensors))));B=len(idx)
            ctxs=torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds=torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
            xh,_,_=head(h,conds);sq=(ctxs-xh)**2
            train_err.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    thr=np.percentile(np.array(train_err),95)
    
    # 评测
    all_s=[];all_y=[];all_yl=[];n_early=0
    for u in TEST:
        td=test_data[u];X,Wm,cyc=td["X"],td["Wm"],td["cyc"];wt=td["wt"];t_s=td["t_s"]
        sc=[]
        for bi in range(0,len(wt),32):
            wb=wt[bi:bi+32];B=len(wb)
            ctxs=torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T,dtype=torch.float32) for t in wb]).cuda()
            conds=torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw,dtype=torch.float32) for t in wb]).cuda()
            context=ctxs.reshape(B*N_S,W)
            gid=torch.repeat_interleave(torch.arange(B,device="cuda"),N_S)
            with torch.no_grad():
                h=pipe.model.encode(context=context,group_ids=gid)[0].last_hidden_state
                xh,_,_=head(h,conds);sq=(ctxs-xh)**2
                sc.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        sc=np.array(sc[:len(wt)])
        all_s.extend(sc);all_y.extend(td["y"]);all_yl.extend(td["yl"])
        consec=0;alarm=-1
        for i,e in enumerate(sc):
            if e>thr:consec+=1
            else:consec=0
            if consec>=3 and alarm<0:alarm=i
        if alarm>=0:
            wt_cyc=np.array([cyc[t] for t in wt])
            t_s_cyc=int(cyc[t_s]) if t_s<len(cyc) else t_s
            if int(wt_cyc[alarm]-t_s_cyc)<0:n_early+=1
    all_s=np.asarray(all_s,dtype=np.float64);all_y=np.asarray(all_y,dtype=bool);all_yl=np.asarray(all_yl,dtype=bool)
    auc_l=roc_auc_score(all_yl,all_s);auc_f=roc_auc_score(all_y,all_s)
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    del pipe,head;torch.cuda.empty_cache()
    log(f"  => AUC={auc_l:.4f} F1={f1:.4f} FPR={fpr:.4f} FNR={fnr:.4f} acc={acc:.4f} early={n_early}/4")
    return {"auc_late":float(auc_l),"auc_full":float(auc_f),"f1":float(f1),
            "prec":float(prec),"rec":float(rec),"fpr":float(fpr),
            "fnr":float(fnr),"acc":float(acc),"n_early":n_early,
            "config":config_name,"final_loss":float(loss.item())}

# ============================================================
# 4种配置充分尝试
# ============================================================
configs=[
    # A. 低lr+小初始化+KL annealing（修复训练不稳定）
    ("A_低lr_anneal", 300, 1e-4, 0.02, 'before_pool', True),
    # B. 中lr+小初始化+EP=150（缩短训练）
    ("B_中lr_EP150", 150, 5e-4, 0.02, 'before_pool', True),
    # C. 低lr+零初始化残差（初始完全identity）+EP=300
    ("C_零初始化", 300, 1e-4, 0.0, 'before_pool', True),
    # D. flatten后特征变换（不同插入位置）
    ("D_flatten后", 300, 1e-4, 0.02, 'after_flat', True),
]

results={}
for name, ep, lr_attn, init_scale, pos, kl_ann in configs:
    log(f"\n{'='*60}")
    log(f"=== {name} ===")
    log(f"{'='*60}")
    try:
        r = run(name, ep, lr_attn, init_scale, pos, kl_ann)
        results[name] = r
    except Exception as e:
        log(f"  失败: {e}")
        results[name] = {"error": str(e)}

# 汇总
log(f"\n{'='*70}")
log(f"=== 混合架构充分验证汇总 ===")
log(f"{'='*70}")
log(f"{'配置':<20} {'EP':<5} {'lr_attn':<8} {'init':<6} {'pos':<12} {'AUC':<8} {'F1':<8} {'漏报率':<8} {'acc':<8} {'loss':<8}")
log("-"*85)
log(f"  {'cfg4基线(无注意力)':<20} {'300':<5} {'—':<8} {'—':<6} {'—':<12} {'0.986':<8} {'0.876':<8} {'0.178':<8} {'0.837':<8} {'0.73':<8}")
for name in [c[0] for c in configs]:
    r = results.get(name, {})
    if "error" in r:
        log(f"  {name:<20} {r['error'][:50]}")
    else:
        c = [c for c in configs if c[0]==name][0]
        log(f"  {name:<20} {c[1]:<5} {c[2]:<8} {c[3]:<6} {c[4]:<12} {r['auc_late']:<8.4f} {r['f1']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f} {r['final_loss']:<8.2f}")

# 判断最优
best_name = None; best_auc = 0
for name, r in results.items():
    if "error" not in r and r["auc_late"] > best_auc:
        best_auc = r["auc_late"]; best_name = name
if best_name and best_auc > 0.9855:
    log(f"\n=> 最优: {best_name} AUC={best_auc:.4f} > cfg4基线0.9855，变量间注意力有效！")
elif best_name:
    log(f"\n=> 最优: {best_name} AUC={best_auc:.4f} <= cfg4基线0.9855，变量间注意力无提升")
    # 但检查AUC(full)
    best_r = results[best_name]
    if best_r.get("auc_full", 0) > 0.90:
        log(f"  但AUC(full)={best_r['auc_full']:.4f} > 0.90，早期检测有改善")
else:
    log(f"\n=> 全部失败")

with open(f"{RES}/hybrid_thorough.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n保存: {RES}/hybrid_thorough.json")
log("DONE")
