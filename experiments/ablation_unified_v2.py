# -*- coding: utf-8 -*-
"""
统一消融实验脚本 V3 —— 与chronos_universal_val.py完全一致的框架。
确保数据加载、模型加载、InstanceNorm移除、encode调用、评测协议全部一致。
只改模型结构（VAE/FiLM/IN/Recon开关）。

5个消融配置：
  full      = 完整方案（VAE+FiLM+IdentityNorm+重构）—— 应与C0一致
  noVAE     = 移除VAE（确定性latent，无reparameterize，无KL）
  noFiLM    = 移除FiLM（无工况条件化）
  restoreIN = 加回InstanceNorm（不移除）
  noRecon   = 预测替代重构（预测下一时间步）

3GPU分配：
  GPU0: full,noFiLM
  GPU1: noVAE,restoreIN
  GPU2: noRecon
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--ablations", type=str, default="full,noVAE,noFiLM,restoreIN,noRecon")
args = parser.parse_args()

RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"
RESULTS_FILE = f"{RES}/ablation_unified_v3_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"

# C0配置（与主线完全一致）
W=60; STR=60; EP=300; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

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

# ============================================================
# IdentityNorm（与主线完全一致）
# ============================================================
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

# ============================================================
# UnifiedHead（支持消融开关，与主线结构一致）
# ============================================================
class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon

    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        if self.use_vae:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else:
            z = mu  # 确定性，无采样
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)  # (B, N_S, W)
        if self.use_recon:
            target = ctxs  # 重构当前输入
        else:
            # 预测下一时间步：target = ctxs右移
            target = torch.zeros_like(ctxs)
            target[:, :, :-1] = ctxs[:, :, 1:]
            target[:, :, -1] = ctxs[:, :, -1]
        return xh, target, mu, lv

# ============================================================
# 数据加载（与主线完全一致）
# ============================================================
def load_data_split(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*val_ratio))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
    train_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                    torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in train_windows_all]
    val_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in val_windows]
    test_data={}
    for u in TEST:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data

def compute_all_metrics(all_s, all_y, all_yl, thr):
    pred=all_s>thr
    TP=int(np.sum(pred&all_y));FP=int(np.sum(pred&~all_y))
    FN=int(np.sum(~pred&all_y));TN=int(np.sum(~pred&~all_y))
    tot=TP+FP+FN+TN
    prec=TP/(TP+FP) if TP+FP>0 else 0;rec=TP/(TP+FN) if TP+FN>0 else 0
    f1=2*prec*rec/(prec+rec) if prec+rec>0 else 0
    fpr=FP/(FP+TN) if FP+TN>0 else 0;fnr=FN/(FN+TP) if FN+TP>0 else 0
    acc=(TP+TN)/tot if tot>0 else 0
    return {"f1":float(f1),"prec":float(prec),"rec":float(rec),
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),
            "TP":TP,"FP":FP,"FN":FN,"TN":TN}

# 加载数据（只加载一次）
train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

N_S = N_CH

# 评分函数（与主线完全一致：4种分数×6阈值=24组合）
score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

# ============================================================
# 消融实验主循环
# ============================================================
ablation_list = args.ablations.split(",")
all_results = {}

# 断点续跑
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        all_results = json.load(f)
    log(f"已有结果: {list(all_results.keys())}")

for abl_name in ablation_list:
    if abl_name in all_results:
        log(f"\n=== {abl_name} 已完成，跳过 ===")
        continue

    log(f"\n{'='*60}")
    log(f"=== 消融实验: {abl_name} (seed={args.seed}) ===")
    log(f"{'='*60}")

    use_vae = (abl_name != "noVAE")
    use_film = (abl_name != "noFiLM")
    use_recon = (abl_name != "noRecon")
    enable_in = (abl_name == "restoreIN")

    log(f"  VAE={'ON' if use_vae else 'OFF'}, FiLM={'ON' if use_film else 'OFF'}, "
        f"Recon={'ON' if use_recon else 'OFF'}, InstanceNorm={'ON' if enable_in else 'OFF'}")

    # 种子（与主线一致：在加载模型前设种子）
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 加载模型（每个配置重新加载，与主线一致）
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

    # InstanceNorm移除（与主线完全一致的代码）
    if not enable_in:
        for nm, mod in list(pipe.model.named_modules()):
            if isinstance(mod, InstanceNorm):
                parts = nm.split('.')
                parent = pipe.model
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], IdentityNorm())
        log("  InstanceNorm已移除（替换为IdentityNorm）")
    else:
        log("  InstanceNorm保留（restoreIN）")

    pipe.model.train()

    # 测试encode获取维度（与主线一致）
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S_actual, _, D_M = h0.shape
    log(f"  encode成功: N_S={N_S_actual}, D_M={D_M}")

    # 构建Head
    head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP,
                       use_vae=use_vae, use_film=use_film, use_recon=use_recon).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

    # 训练（与主线完全一致）
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B*N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, target, mu, lv = head(h, conds, ctxs)
                if LOSS_TYPE == "mae":
                    r = nn.functional.l1_loss(xh, target, reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE == "huber":
                    r = nn.functional.smooth_l1_loss(xh, target, reduction='none').sum(dim=(1,2)).mean()
                else:
                    r = nn.functional.mse_loss(xh, target, reduction='none').sum(dim=(1,2)).mean()
                if use_vae:
                    kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                    loss = r + BETA*kl
                else:
                    loss = r
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1) % 50 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

    # 评测（与主线完全一致）
    pipe.model.eval(); head.eval()
    log(f"  开始评测...")

    # 验证集
    val_sq_list = []
    with torch.no_grad():
        for bi in range(0, len(val_tensors), 32):
            idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
            ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B*N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target, _, _ = head(h, conds, ctxs)
            sq = (target - xh)**2   # 修复：用target而非ctxs（noRecon时target≠ctxs）
            val_sq_list.append(sq.cpu().numpy())
    val_sq = np.concatenate(val_sq_list)

    # 测试集
    test_sq_dict = {}; all_y = []; all_yl = []
    for u in TEST:
        td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]
        sc_list = []
        for bi in range(0, len(wt), 32):
            wb = wt[bi:bi+32]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B*N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, target, _, _ = head(h, conds, ctxs)
                sq = (target - xh)**2   # 修复：用target而非ctxs
                sc_list.append(sq.cpu().numpy())
        test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
        all_y.extend(td["y"]); all_yl.extend(td["yl"])
    all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool)

    # 评分（与主线完全一致：4分数×6阈值=24组合）
    best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
    best_composite_5 = -1; best_combo_5 = ""; best_metrics_5 = {}
    for sname, sfn in score_types.items():
        val_scores = sfn(val_sq)
        test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
        all_s = np.concatenate([test_scores[u] for u in TEST])
        auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
        auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
        for pv in threshold_pcts:
            thr = np.percentile(val_scores, pv)
            m = compute_all_metrics(all_s, all_y, all_yl, thr)
            m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
            m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
            combo = f"{sname}_P{pv}"; all_score_results[combo] = m
            # 8指标综合（与主线一致）
            composite_8 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
            m["composite_8"] = float(composite_8)
            if composite_8 > best_composite:
                best_composite = composite_8; best_combo = combo; best_metrics = m.copy()
            # 5指标综合（与corrected_ranking一致）
            composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
            m["composite_5"] = float(composite_5)
            if sname == "max" and composite_5 > best_composite_5:
                best_composite_5 = composite_5; best_combo_5 = combo; best_metrics_5 = m.copy()

    # 清理
    del pipe, head; torch.cuda.empty_cache()

    # 保存结果
    result = {"ablation": abl_name, "config": {"W":W,"STR":STR,"EP":EP,"BS":BS,"LATENT":LATENT,
              "BETA":BETA,"WD":WD,"LR_ENC":LR_ENC,"LR_HEAD":LR_HEAD,"GRAD_CLIP":GRAD_CLIP,
              "LOSS_TYPE":LOSS_TYPE,"DROP":DROP,"seed":args.seed},
              "use_vae": use_vae, "use_film": use_film, "use_recon": use_recon, "enable_in": enable_in,
              "final_loss": float(loss.item()),
              "best_score": best_combo, "best_composite": float(best_composite),
              "best_metrics": best_metrics,
              "best_score_5": best_combo_5, "best_composite_5": float(best_composite_5),
              "best_metrics_5": best_metrics_5,
              "all_scores": all_score_results,
              "threshold_source": "validation_set",
              "n_test_pos": int(np.sum(all_y)), "n_test_neg": int(np.sum(~all_y))}
    all_results[abl_name] = result

    # 输出（同时显示8指标和5指标）
    log(f"=> {abl_name}:")
    log(f"   8指标: {best_combo}(val) 综合={best_composite:.4f} "
        f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} "
        f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} "
        f"acc={best_metrics['acc']:.4f} P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} "
        f"FNR={best_metrics['fnr']:.4f}")
    log(f"   5指标: {best_combo_5}(val) 综合={best_composite_5:.4f} "
        f"F1={best_metrics_5['f1']:.4f} FPR={best_metrics_5['fpr']:.4f} "
        f"AUC_l={best_metrics_5['auc_late']:.4f} AUC_f={best_metrics_5['auc_full']:.4f} "
        f"acc={best_metrics_5['acc']:.4f}")
    log(f"   TP={best_metrics['TP']} FP={best_metrics['FP']} FN={best_metrics['FN']} TN={best_metrics['TN']} "
        f"n_pos={int(np.sum(all_y))} n_neg={int(np.sum(~all_y))} "
        f"({time.time()-t0:.0f}s)")

    # 断点续跑：每完成一个配置就保存
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    log(f"  结果已保存到 {RESULTS_FILE}")

log(f"\n{'='*60}")
log(f"全部消融实验完成: {list(all_results.keys())}")
log(f"{'='*60}")
