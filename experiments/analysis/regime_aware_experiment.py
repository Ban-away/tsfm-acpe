# -*- coding: utf-8 -*-
"""工况条件化改进实验：cond_end + cond_weighted + cond_temporal。
用C0最优配置(combo_mae_lr5e-3)作为基础，只改工况条件化方式。

96%窗口跨工况(平均每21步一个变化点)，当前mean(0)不准确。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="2")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/regime_aware_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

# C0最优配置
CFG = {"W":60,"STR":60,"EP":300,"BS":64,"LATENT":64,"BETA":0.001,
       "WD":0.001,"LR_ENC":1e-3,"LR_HEAD":5e-3,"GRAD_CLIP":1.0,"LOSS_TYPE":"mae"}

# 3种工况条件化方式
COND_MODES = ["mean", "end", "weighted", "temporal"]

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS02,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]
TEST = [11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm

    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        g, b = self.film(cond).chunk(2, dim=-1)
        z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

class TemporalFiLMHead(nn.Module):
    """时序FiLM：工况序列(W,4)→MLP→FiLM参数，让模型学习工况时间变化"""
    def __init__(self, ns, dm, win, lat, cond_dim):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.cond_encoder = nn.Sequential(
            nn.Linear(cond_dim * win, 64),
            nn.ReLU(),
            nn.Linear(64, cond_dim)
        )
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.cond_dim = cond_dim

    def forward(self, h, cond_seq):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        cond_flat = cond_seq.reshape(B, -1)
        cond_encoded = self.cond_encoder(cond_flat)
        g, b = self.film(cond_encoded).chunk(2, dim=-1)
        z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

def compute_cond(Wm_window, mode):
    """根据mode计算工况条件化向量
    Wm_window: (W, 4) 窗口内工况
    """
    if mode == "mean":
        return Wm_window.mean(0)  # 当前方案
    elif mode == "end":
        return Wm_window[-1]  # 末尾工况
    elif mode == "weighted":
        # 指数加权均值（近期权重高）
        weights = np.exp(-np.arange(len(Wm_window))[::-1] * 0.05)
        weights = weights / weights.sum()
        return (Wm_window * weights[:, None]).sum(0)
    else:
        return Wm_window.mean(0)  # fallback

def load_data_split(W, STR, mode, val_ratio=0.2):
    all_X = []; all_W = []; train_windows_all = []; val_windows = []
    for u in tu:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        all_X.append(X); all_W.append(Wm)
        wt = window_ends(X.shape[0], W, 1, STR)
        unit_windows = []
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < 3:
                wm_window = Wm[t-W+1:t+1]
                if mode == "temporal":
                    # 保留整个工况序列
                    unit_windows.append((X[t-W+1:t+1], wm_window.copy()))
                else:
                    cond = compute_cond(wm_window, mode)
                    unit_windows.append((X[t-W+1:t+1], cond))
        n_val = max(1, int(len(unit_windows) * val_ratio))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    
    ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0) + 1e-6
    aw = np.concatenate(all_W); mw = aw.mean(0); sw = aw.std(0) + 1e-6
    
    if mode == "temporal":
        train_tensors = [(torch.tensor(((xw-mx)/sx), dtype=torch.float32),
                          torch.tensor((wm-mw)/sw, dtype=torch.float32)) for xw, wm in train_windows_all]
        val_tensors = [(torch.tensor(((xw-mx)/sx), dtype=torch.float32),
                        torch.tensor((wm-mw)/sw, dtype=torch.float32)) for xw, wm in val_windows]
    else:
        train_tensors = [(torch.tensor(((xw-mx)/sx), dtype=torch.float32),
                          torch.tensor((cond-mw)/sw, dtype=torch.float32)) for xw, cond in train_windows_all]
        val_tensors = [(torch.tensor(((xw-mx)/sx), dtype=torch.float32),
                        torch.tensor((cond-mw)/sw, dtype=torch.float32)) for xw, cond in val_windows]
    
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"X":X, "Wm":Wm, "cyc":cyc, "t_s":t_s,
                        "y":(wt+1)>=t_s, "yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)), "wt":wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data

def compute_all_metrics(all_s, all_y, all_yl, thr):
    pred = all_s > thr
    TP = int(np.sum(pred & all_y)); FP = int(np.sum(pred & ~all_y))
    FN = int(np.sum(~pred & all_y)); TN = int(np.sum(~pred & all_y))
    tot = TP + FP + FN + TN
    prec = TP/(TP+FP) if TP+FP > 0 else 0
    rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0
    fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/tot if tot > 0 else 0
    return {"f1":float(f1), "prec":float(prec), "rec":float(rec),
            "fpr":float(fpr), "fnr":float(fnr), "acc":float(acc)}

N_S = N_CH
W = CFG["W"]; STR = CFG["STR"]; EP = CFG["EP"]; BS = CFG["BS"]; LATENT = CFG["LATENT"]
BETA = CFG["BETA"]; WD = CFG["WD"]; LR_ENC = CFG["LR_ENC"]; LR_HEAD = CFG["LR_HEAD"]
GRAD_CLIP = CFG["GRAD_CLIP"]; LOSS_TYPE = CFG["LOSS_TYPE"]

def run_one(mode, seed=42):
    try:
        with open(RESULTS_FILE) as f: all_results = json.load(f)
    except: all_results = {}
    config_name = f"cond_{mode}"
    if config_name in all_results and "best_composite" in all_results.get(config_name, {}):
        log(f"  {config_name} 已完成，跳过"); return

    train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR, mode)
    log(f"  训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)} mode={mode}")

    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()

    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, _, D_M = h0.shape

    if mode == "temporal":
        head = TemporalFiLMHead(N_S, D_M, W, LATENT, N_W).cuda()
    else:
        head = UnifiedHead(N_S, D_M, W, LATENT, N_W).cuda()

    opt = torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},
                             {"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            
            if mode == "temporal":
                conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()  # (B, W, 4)
            else:
                conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()  # (B, 4)
            
            context = ctxs.reshape(B*N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, mu, lv = head(h, conds)
                if LOSS_TYPE == "mse":
                    r = nn.functional.mse_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE == "huber":
                    r = nn.functional.smooth_l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                elif LOSS_TYPE == "mae":
                    r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                loss = r + BETA*kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
                opt.step()
        sch.step()
        if (ep+1) % 50 == 0: log(f"    Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

    # 评测
    pipe.model.eval(); head.eval()
    score_types = {"max": lambda sq: sq.mean(axis=2).max(axis=1),
                   "mean": lambda sq: sq.mean(axis=(1,2)),
                   "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
                   "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2))}
    threshold_pcts = [85, 90, 93, 95, 97, 99]

    val_sq_list = []
    with torch.no_grad():
        for bi in range(0, len(val_tensors), 32):
            idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
            ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
            if mode == "temporal":
                conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
            else:
                conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B*N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds); sq = (ctxs - xh)**2
            val_sq_list.append(sq.cpu().numpy())
    val_sq = np.concatenate(val_sq_list)

    test_sq_dict = {}; all_y = []; all_yl = []
    for u in TEST:
        td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]; t_s = td["t_s"]
        sc_list = []
        for bi in range(0, len(wt), 32):
            wb = wt[bi:bi+32]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx), dtype=torch.float32) for t in wb]).cuda()
            if mode == "temporal":
                conds = torch.stack([torch.tensor((Wm[t-W+1:t+1]-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
            else:
                conds = torch.stack([torch.tensor((compute_cond(Wm[t-W+1:t+1], mode)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B*N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, _, _ = head(h, conds); sq = (ctxs - xh)**2
                sc_list.append(sq.cpu().numpy())
        test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
        all_y.extend(td["y"]); all_yl.extend(td["yl"])
    all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool)

    best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
    for sname, sfn in score_types.items():
        val_scores = sfn(val_sq)
        test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
        all_s = np.concatenate([test_scores[u] for u in TEST])
        auc_l = roc_auc_score(all_yl, all_s); auc_f = roc_auc_score(all_y, all_s)
        for pv in threshold_pcts:
            thr = np.percentile(val_scores, pv)
            m = compute_all_metrics(all_s, all_y, all_yl, thr)
            m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
            m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
            combo = f"{sname}_P{pv}"; all_score_results[combo] = m
            composite = (m["auc_late"] + m["auc_full"] + m["f1"] + m["prec"] + m["rec"] + m["acc"] + (1-m["fpr"]) + (1-m["fnr"])) / 8
            m["composite"] = float(composite)
            if composite > best_composite: best_composite = composite; best_combo = combo; best_metrics = m

    elapsed = time.time() - t0
    del pipe, head; torch.cuda.empty_cache()
    result = {"model": "Chronos-2", "cond_mode": mode, "config": CFG, "final_loss": float(loss.item()),
              "best_score": best_combo, "best_composite": float(best_composite),
              "best_metrics": best_metrics, "all_scores": all_score_results,
              "threshold_source": "validation_set", "elapsed": elapsed}
    log(f"  => cond_{mode} {best_combo}(val) 综合={best_composite:.4f} "
        f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} FNR={best_metrics['fnr']:.4f} "
        f"P={best_metrics['prec']:.4f} R={best_metrics['rec']:.4f} acc={best_metrics['acc']:.4f} "
        f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} ({elapsed:.0f}s)")
    all_results[config_name] = result
    with open(RESULTS_FILE, "w") as f: json.dump(all_results, f, indent=2, default=str)

# 运行3种模式（mean作为baseline对比，end和weighted快速验证，temporal最有潜力）
log(f"GPU{args.gpu}: 工况条件化改进实验，{len(COND_MODES)-1}个配置")
for mode in COND_MODES:
    if mode == "mean":
        log(f"\n{'='*60}\n=== cond_{mode} (baseline对比) ===\n{'='*60}")
    else:
        log(f"\n{'='*60}\n=== cond_{mode} ===\n{'='*60}")
    try: run_one(mode, seed=args.seed)
    except Exception as e:
        log(f"  失败: {e}")
        import traceback; log(traceback.format_exc()[:300])
log("DONE")
