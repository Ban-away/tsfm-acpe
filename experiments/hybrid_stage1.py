# -*- coding: utf-8 -*-
"""混合架构探索：Chronos-2 + 倒置注意力 + VAE + FiLM

阶段1：冻结Chronos-2，只训练倒置注意力层+VAE+FiLM，EP=50快速验证
判断标准：AUC(full) > 0.92？AUC(late) >= 0.985？

架构设计（非简单组合）：
1. Chronos-2编码器（冻结）→ (B, 14, 768) 时间特征
2. 倒置注意力层：
   - 自注意力(14变量token间) + 残差连接
   - 可学习稀疏门控：gate = sigmoid(Linear(14,14))，控制变量间注意力强度
3. 变量重要性加权pooling：
   - α = softmax(Linear(768,1)) → 14个变量权重
   - pooled = Σ α_i * h_i → (B, 768)（替代flatten 10752，降参数93%）
4. VAE: (B, 768) → μ,σ → z（reparameterize）
5. FiLM: 工况(4) → γ,β → z' = z*(1+γ)+β
6. Decoder: (B, 64) → (B, 14, 768) → (B, 14, W) 重构
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

# 最优配置（cfg4）
W=60; STR=60; EP=50; BS=64; LATENT=64; BETA=0.001; DROP=0.2; WD=0.001
LR_NEW=1e-3  # 新增层的lr（Chronos-2冻结不需要lr）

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

# === 数据加载 ===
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
log(f"训练窗:{len(train_tensors)} 通道:{N_CH} 配置:W={W}/EP={EP}/冻结Chronos-2")

# === 混合架构模型 ===
class CrossVarAttention(nn.Module):
    """变量间注意力层（带残差+稀疏门控）"""
    def __init__(self, d_model=768, n_var=14, nhead=8, drop=0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model*2), nn.GELU(), nn.Dropout(drop),
            nn.Linear(d_model*2, d_model), nn.Dropout(drop))
        self.norm2 = nn.LayerNorm(d_model)
        # 可学习稀疏门控：控制哪些变量对应该交互
        self.gate = nn.Parameter(torch.randn(n_var, n_var) * 0.01)
        self.n_var = n_var
    def forward(self, h):
        # h: (B, n_var, d_model)
        B = h.shape[0]
        # 稀疏门控掩码
        mask = torch.sigmoid(self.gate)  # (n_var, n_var)
        # 自注意力（变量间）
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        # 门控：每个变量对的注意力强度可学习
        attn_out = attn_out * mask.unsqueeze(0).expand(B, -1, -1).mean(-1, keepdim=True)
        # 残差连接 + LayerNorm
        h = self.norm(h + attn_out)
        # FFN + 残差
        h = self.norm2(h + self.ffn(h))
        return h

class VarWeightedPooling(nn.Module):
    """变量重要性加权pooling"""
    def __init__(self, d_model=768, n_var=14):
        super().__init__()
        self.weight = nn.Linear(d_model, 1)  # 每个变量的重要性分数
    def forward(self, h):
        # h: (B, n_var, d_model)
        alpha = torch.softmax(self.weight(h).squeeze(-1), dim=-1)  # (B, n_var)
        pooled = (h * alpha.unsqueeze(-1)).sum(dim=1)  # (B, d_model)
        return pooled, alpha

class HybridModel(nn.Module):
    """混合架构：Chronos-2(冻结) + 倒置注意力 + 加权pooling + VAE + FiLM"""
    def __init__(self, n_ch=14, n_w=4, win=60, d_model=768, latent=64, drop=0.2):
        super().__init__()
        self.n_ch = n_ch
        self.d_model = d_model
        # 倒置注意力层
        self.cross_var_attn = CrossVarAttention(d_model, n_ch, 8, drop)
        # 变量加权pooling
        self.var_pool = VarWeightedPooling(d_model, n_ch)
        # VAE
        self.to_mu = nn.Linear(d_model, latent)
        self.to_logvar = nn.Linear(d_model, latent)
        # FiLM
        self.film = nn.Linear(n_w, latent * 2)
        # Decoder
        self.from_latent = nn.Linear(latent, n_ch * d_model)
        self.recon = nn.Linear(d_model, win)
    def forward(self, chronos_output, cond):
        # chronos_output: (B, n_ch, d_model) — Chronos-2编码后的pool特征
        h = self.cross_var_attn(chronos_output)  # (B, n_ch, d_model)
        pooled, alpha = self.var_pool(h)  # (B, d_model), (B, n_ch)
        # VAE
        mu = self.to_mu(pooled)
        logvar = self.to_logvar(pooled)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        # FiLM
        g, b = self.film(cond).chunk(2, dim=-1)
        z = z * (1 + g) + b
        # Decoder
        h_dec = self.from_latent(z).reshape(-1, self.n_ch, self.d_model)
        x_hat = self.recon(h_dec)  # (B, n_ch, win)
        return x_hat, mu, logvar, alpha

# === 训练+评测 ===
N_S = N_CH
def run_hybrid(seed=42):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 加载Chronos-2（冻结）
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    # 移除InstanceNorm
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    # 冻结
    for p in pipe.model.parameters(): p.requires_grad = False
    pipe.model.eval()
    
    # 探测形状
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.no_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, _, D_M = h0.shape
    log(f"  Chronos-2输出: {N_S}变量, d_model={D_M}")
    
    # 混合模型
    model = HybridModel(N_CH, N_W, W, D_M, LATENT, DROP).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR_NEW, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():  # Chronos-2冻结，不计算梯度
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                pooled = h[:, :-2, :].mean(dim=1).reshape(B, N_S, D_M)  # (B, 14, 768)
            x_hat, mu, logvar, alpha = model(pooled, conds)
            r = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1).mean()
            loss = r + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
        if (ep+1) % 10 == 0:
            log(f"    Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
            # 打印变量权重
            if (ep+1) % 25 == 0:
                log(f"    变量权重α: {alpha[0].cpu().detach().numpy().round(3)}")
    
    # 训练阈值
    model.eval(); train_err = []
    with torch.no_grad():
        for bi in range(0, len(train_tensors), 32):
            idx = list(range(bi, min(bi+32, len(train_tensors)))); B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            pooled = h[:, :-2, :].mean(dim=1).reshape(B, N_S, D_M)
            x_hat, _, _, _ = model(pooled, conds)
            sq = (ctxs - x_hat) ** 2
            train_err.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
    thr = np.percentile(np.array(train_err), 95)
    
    # 评测
    all_s = []; all_y = []; all_yl = []
    for u in TEST:
        td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]
        sc = []
        for bi in range(0, len(wt), 32):
            wb = wt[bi:bi+32]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                pooled = h[:, :-2, :].mean(dim=1).reshape(B, N_S, D_M)
                x_hat, _, _, _ = model(pooled, conds)
                sq = (ctxs - x_hat) ** 2
                sc.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        sc = np.array(sc[:len(wt)])
        all_s.extend(sc); all_y.extend(td["y"]); all_yl.extend(td["yl"])
    
    all_s = np.asarray(all_s, dtype=np.float64)
    all_y = np.asarray(all_y, dtype=bool)
    all_yl = np.asarray(all_yl, dtype=bool)
    auc_l = roc_auc_score(all_yl, all_s)
    auc_f = roc_auc_score(all_y, all_s)
    pred = all_s > thr
    TP = int(np.sum(pred & all_y)); FP = int(np.sum(pred & ~all_y))
    FN = int(np.sum(~pred & all_y)); TN = int(np.sum(~pred & ~all_y))
    tot = TP + FP + FN + TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/tot if tot > 0 else 0
    
    del pipe, model; torch.cuda.empty_cache()
    return {"auc_late": float(auc_l), "auc_full": float(auc_f), "f1": float(f1),
            "prec": float(prec), "rec": float(rec), "fpr": float(fpr),
            "fnr": float(fnr), "acc": float(acc), "loss": float(loss.item())}

# ============================================================
# 阶段1：快速验证
# ============================================================
log(f"\n{'='*60}")
log(f"=== 混合架构阶段1：冻结Chronos-2 + 倒置注意力 + VAE + FiLM ===")
log(f"=== EP={EP} 快速验证 ===")
log(f"{'='*60}")

r = run_hybrid(seed=42)
log(f"\n=== 结果 ===")
log(f"  AUC(late)={r['auc_late']:.4f} AUC(full)={r['auc_full']:.4f}")
log(f"  F1={r['f1']:.4f} 精确率={r['prec']:.4f} 召回率={r['rec']:.4f}")
log(f"  误报率={r['fpr']:.4f} 漏报率={r['fnr']:.4f} 准确率={r['acc']:.4f}")

# 判断
log(f"\n=== 判断 ===")
log(f"  AUC(full) > 0.92? {'是✅' if r['auc_full'] > 0.92 else '否❌'} (实际={r['auc_full']:.4f})")
log(f"  AUC(late) >= 0.985? {'是✅' if r['auc_late'] >= 0.985 else '否❌'} (实际={r['auc_late']:.4f})")
log(f"  F1 > 0.86? {'是✅' if r['f1'] > 0.86 else '否❌'} (实际={r['f1']:.4f})")

# 对比
log(f"\n=== 对比 ===")
log(f"  {'配置':<25} {'AUC(late)':<10} {'AUC(full)':<10} {'F1':<8} {'漏报率':<8} {'准确率':<8}")
log(f"  {'Chronos-2(cfg4)':<25} {'0.986':<10} {'0.892':<10} {'0.876':<8} {'0.178':<8} {'0.837':<8}")
log(f"  {'混合架构(阶段1)':<25} {r['auc_late']:<10.4f} {r['auc_full']:<10.4f} {r['f1']:<8.4f} {r['fnr']:<8.4f} {r['acc']:<8.4f}")
log(f"  {'iTrans参照':<25} {'0.986':<10} {'0.892':<10} {'0.882':<8} {'0.180':<8} {'0.839':<8}")

if r['auc_full'] > 0.92 and r['auc_late'] >= 0.985:
    log(f"\n=> 混合架构有效！进入阶段2（微调）")
elif r['auc_late'] >= 0.985:
    log(f"\n=> AUC(late)达标但AUC(full)未达标，变量间交互对早期检测帮助有限")
    log(f"=> 建议进入阶段2微调尝试（可能微调后改善）")
else:
    log(f"\n=> 混合架构无效，走分支B（Chronos-2为主线）")

with open(f"{RES}/hybrid_stage1.json", "w") as f:
    json.dump(r, f, indent=2)
log(f"\n保存: {RES}/hybrid_stage1.json")
log("DONE")
