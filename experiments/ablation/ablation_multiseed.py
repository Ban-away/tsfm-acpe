# -*- coding: utf-8 -*-
"""
消融多种子验证：full/noVAE/noRecon × seeds[42,123,456]
解决"消融单种子差异不显著"的P0问题。
基于ablation_unified_v2.py（V3修复版），只改seed参数。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--seeds", type=str, default="42,123,456")
parser.add_argument("--ablations", type=str, default="full,noVAE,noRecon")
args = parser.parse_args()

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/ablation_multiseed_gpu{args.gpu}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"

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
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon
    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        if self.use_vae: z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else: z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        if self.use_recon: target = ctxs
        else:
            target = torch.zeros_like(ctxs)
            target[:, :, :-1] = ctxs[:, :, 1:]
            target[:, :, -1] = ctxs[:, :, -1]
        return xh, target, mu, lv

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
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc),"TP":TP,"FP":FP,"FN":FN,"TN":TN}

score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")
N_S = N_CH

# 断点续跑
all_results = {}
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f: all_results = json.load(f)
    log(f"已有结果: {list(all_results.keys())}")

seeds = [int(s) for s in args.seeds.split(",")]
ablations = args.ablations.split(",")

for abl_name in ablations:
    use_vae = (abl_name != "noVAE")
    use_film = (abl_name != "noFiLM")
    use_recon = (abl_name != "noRecon")
    enable_in = (abl_name == "restoreIN")

    for seed in seeds:
        result_key = f"{abl_name}_seed{seed}"
        if result_key in all_results:
            log(f"=== {result_key} 已完成，跳过 ===")
            continue

        log(f"\n{'='*60}")
        log(f"=== {result_key} ===")
        log(f"{'='*60}")

        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        torch.cuda.manual_seed_all(seed)

        pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
        if not enable_in:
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
        N_S_actual, _, D_M = h0.shape

        head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP,
                           use_vae=use_vae, use_film=use_film, use_recon=use_recon).cuda()
        opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                                 {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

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

        pipe.model.eval(); head.eval()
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
                sq = (target - xh)**2
                val_sq_list.append(sq.cpu().numpy())
        val_sq = np.concatenate(val_sq_list)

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
                    sq = (target - xh)**2
                    sc_list.append(sq.cpu().numpy())
            test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
            all_y.extend(td["y"]); all_yl.extend(td["yl"])
        all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool)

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
                composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
                if sname == "max" and composite_5 > best_composite_5:
                    best_composite_5 = composite_5; best_combo_5 = f"{sname}_P{pv}"; best_metrics_5 = m

        del pipe, head; torch.cuda.empty_cache()

        result = {"ablation": abl_name, "seed": seed,
                  "best_composite_5": float(best_composite_5),
                  "best_metrics_5": best_metrics_5,
                  "best_combo_5": best_combo_5,
                  "n_test_pos": int(np.sum(all_y)), "n_test_neg": int(np.sum(~all_y))}
        all_results[result_key] = result
        log(f"=> {result_key}: 综合5={best_composite_5:.4f} F1={best_metrics_5['f1']:.4f} "
            f"FPR={best_metrics_5['fpr']:.4f} AUC_l={best_metrics_5['auc_late']:.4f} ({time.time()-t0:.0f}s)")

        with open(RESULTS_FILE, "w") as f:
            json.dump(all_results, f, indent=2, default=str)

# 汇总统计
log(f"\n{'='*60}")
log(f"多种子汇总统计")
log(f"{'='*60}")
for abl_name in ablations:
    comps = []; f1s = []
    for seed in seeds:
        key = f"{abl_name}_seed{seed}"
        if key in all_results:
            comps.append(all_results[key]["best_composite_5"])
            f1s.append(all_results[key]["best_metrics_5"]["f1"])
    if comps:
        log(f"  {abl_name}: 综合={np.mean(comps):.4f}±{np.std(comps):.4f} F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} (n={len(comps)})")

# t检验
if "full_seed42" in all_results and "noVAE_seed42" in all_results:
    from scipy import stats as sp_stats
    full_comps = [all_results[f"full_seed{s}"]["best_composite_5"] for s in seeds if f"full_seed{s}" in all_results]
    for abl_name in ["noVAE", "noRecon"]:
        abl_comps = [all_results[f"{abl_name}_seed{s}"]["best_composite_5"] for s in seeds if f"{abl_name}_seed{s}" in all_results]
        if len(full_comps) >= 2 and len(abl_comps) >= 2:
            t, p = sp_stats.ttest_ind(full_comps, abl_comps)
            log(f"  t-test full vs {abl_name}: t={t:.3f} p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns'}")

log(f"\nDONE")
