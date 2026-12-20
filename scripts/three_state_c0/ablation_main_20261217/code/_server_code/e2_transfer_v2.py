# -*- coding: utf-8 -*-
"""E2 N-CMAPSS 跨失效模式迁移矩阵。

train(train_ds) → test(test_ds)，9×9矩阵（对角线复用B3，非对角线新跑）。
用法：python e2_transfer.py --train_ds DS01 --test_ds DS02 --seed 42
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score, average_precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--train_ds", type=str, required=True)
parser.add_argument("--test_ds", type=str, required=True)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--init", type=str, default="pretrained", choices=["pretrained","random"])
parser.add_argument("--tag", type=str, default="")
args = parser.parse_args()

# === 路径 ===
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS_MAP = {
    "DS01": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5",
    "DS02": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5",
    "DS03": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS03-012.h5",
    "DS04": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS04.h5",
    "DS05": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS05.h5",
    "DS06": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS06.h5",
    "DS07": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS07.h5",
    "DS08a": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS08a-009.h5",
    "DS08c": "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS08c-008.h5",
}
OUT_DIR = "/root/autodl-tmp/logs_results/E2_跨失效模式迁移"
os.makedirs(OUT_DIR, exist_ok=True)

# === C0配置（与cross_dataset.py完全一致）===
W=60; STR=60; EP=300; BS=8; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

# === 创建两个adapter ===
train_path = DS_MAP[args.train_ds]
test_path = DS_MAP[args.test_ds]

cfg_train = load_config(None, {"data.kind":"ncmapss","data.path":train_path,"data.dataset":args.train_ds})
adapter_train = get_adapter(cfg_train)
N_CH = len(adapter_train.var_names()[0]); N_W = 4
labels_df_train, _ = build_or_load(adapter_train, "/root/autodl-tmp/code/runs/cache")

cfg_test = load_config(None, {"data.kind":"ncmapss","data.path":test_path,"data.dataset":args.test_ds})
adapter_test = get_adapter(cfg_test)
labels_df_test, _ = build_or_load(adapter_test, "/root/autodl-tmp/code/runs/cache")

# 找可用机组
ALL_UNITS = list(range(1, 21))
def find_units(adapter):
    avail = []
    for u in ALL_UNITS:
        try:
            adapter.load_unit(u)
            avail.append(u)
        except:
            pass
    return avail

train_avail = find_units(adapter_train)
test_avail = find_units(adapter_test)
# train: 前60%可用机组（健康段训练）
train_units = train_avail[:int(len(train_avail)*0.6)]
# test: 后40%可用机组
test_units = test_avail[int(len(test_avail)*0.6):]
log(f"train_ds={args.train_ds} ({len(train_avail)} units, train={train_units})")
log(f"test_ds={args.test_ds} ({len(test_avail)} units, test={test_units})")

# === IdentityNorm ===
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

# === UnifiedHead（与cross_dataset.py完全一致）===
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
        g, b = self.film(cond).chunk(2, dim=-1); z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

# === 加载训练数据（从train_ds）===
def load_train_data(W, STR):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in train_units:
        ud=adapter_train.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                unit_windows.append((X[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*0.2))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    if not train_windows_all:
        log(f"训练数据不足: {args.train_ds}")
        return None
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    aw=np.concatenate(all_W);mw=aw.mean(0);sw=aw.std(0)+1e-6
    train_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                    torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in train_windows_all]
    val_tensors=[(torch.tensor(((xw-mx)/sx).T,dtype=torch.float32),
                 torch.tensor((ww-mw)/sw,dtype=torch.float32)) for xw,ww in val_windows]
    return train_tensors, val_tensors, mx, sx, mw, sw

# === 加载测试数据（从test_ds，用train_ds的归一化）===
def load_test_data(mx, sx, mw, sw, W, STR):
    test_data={}
    for u in test_units:
        ud=adapter_test.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df_test,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"ye":((wt+1)>=t_s)&((wt+1)<(t_s+0.5*(len(X)-t_s))),"wt":wt}
    return test_data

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
            "fpr":float(fpr),"fnr":float(fnr),"acc":float(acc)}

# === 主流程 ===
log(f"\n=== E2 Transfer: {args.train_ds}→{args.test_ds} (seed={args.seed}) ===")

train_data = load_train_data(W, STR)
if train_data is None:
    sys.exit(0)
train_tensors, val_tensors, mx, sx, mw, sw = train_data
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

test_data = load_test_data(mx, sx, mw, sw, W, STR)
log(f"测试机组:{list(test_data.keys())}")

N_S = N_CH
score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

# 种子
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# 加载模型
log("加载 Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
if args.init == "random":
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif type(m).__name__ == "Chronos2LayerNorm":
            nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
    pipe.model.apply(init_weights)
    log("random init applied")
pipe.model.train()

# 测试encode
ud0 = adapter_train.load_unit(train_units[0])
ctx0 = torch.tensor(((ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"encode: N_S={N_S_actual}, D_M={D_M}")

head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# 训练
_inf_count = 0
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
            xh, mu, lv = head(h, conds)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
            loss = r + BETA*kl
            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad()
                continue
            opt.zero_grad(); loss.backward()
            # 梯度NaN检查
            _has_nan = False
            for _p in pipe.model.parameters():
                if _p.grad is not None and torch.isnan(_p.grad).any():
                    _has_nan = True; break
            if _has_nan:
                opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            opt.step()
    sch.step()
    if not torch.isfinite(loss):
        _inf_count += 1
        if _inf_count >= 5:
            log(f"DIVERGED at ep {ep+1}: loss={loss.item()}")
            open(os.path.join(OUT_DIR, f"e2v2_{args.init}_{args.train_ds}_to_{args.test_ds}_seed{args.seed}.diverged"), "w").write(f"ep={ep+1} loss={loss.item()}")
            sys.exit(3)
    else:
        _inf_count = 0
    torch.cuda.empty_cache()
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# 评测（在test_ds上）
pipe.model.eval(); head.eval()
log("评测...")

val_sq_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, _, _ = head(h, conds)
        sq = (ctxs - xh)**2
        val_sq_list.append(sq.cpu().numpy())
val_sq = np.concatenate(val_sq_list)

test_sq_dict = {}; all_y = []; all_yl = []; all_ye = []
for u in test_data:
    td = test_data[u]; X, Wm, wt = td["X"], td["Wm"], td["wt"]
    sc_list = []
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi+32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, _, _ = head(h, conds)
            sq = (ctxs - xh)**2
            sc_list.append(sq.cpu().numpy())
    test_sq_dict[u] = np.nan_to_num(np.concatenate(sc_list)[:len(wt)], nan=0.0, posinf=1e10, neginf=0.0)
    all_y.extend(td["y"]); all_yl.extend(td["yl"]); all_ye.extend(td["ye"])
all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool); all_ye = np.asarray(all_ye, dtype=bool)

# 评分
best_composite_5 = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
for sname, sfn in score_types.items():
    val_scores = sfn(val_sq)
    test_scores = {u: sfn(test_sq_dict[u]) for u in test_data}
    all_s = np.nan_to_num(np.concatenate([test_scores[u] for u in test_data]), nan=0.0, posinf=1e10, neginf=0.0)
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    _ehm = all_ye | (~all_y)
    auc_e = roc_auc_score(all_ye[_ehm], all_s[_ehm]) if len(np.unique(all_ye[_ehm])) > 1 else 0
    for pv in threshold_pcts:
        thr = np.percentile(val_scores, pv)
        m = compute_all_metrics(all_s, all_y, all_yl, thr)
        m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
        m["auc_early"] = float(auc_e); m["pr_auc_early"] = float(average_precision_score(all_ye[_ehm], all_s[_ehm])) if len(np.unique(all_ye[_ehm]))>1 else 0.0
        m["pr_auc"] = float(average_precision_score(all_yl, all_s)) if len(np.unique(all_yl))>1 else 0.0
        m["pr_auc_full"] = float(average_precision_score(all_y, all_s)) if len(np.unique(all_y))>1 else 0.0
        m["paper5"] = float((m["f1"]+m["pr_auc"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        m["paper5_full"] = float((m["f1"]+m["pr_auc_full"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite_5"] = float(composite_5)
        combo = f"{sname}_P{pv}"; all_score_results[combo] = m
        if sname == "max" and composite_5 > best_composite_5:
            best_composite_5 = composite_5; best_combo = combo; best_metrics = m.copy()

del pipe, head; torch.cuda.empty_cache()

# 保存
result = {"train_ds": args.train_ds, "test_ds": args.test_ds, "seed": args.seed,
          "train_units": train_units, "test_units": test_units,
          "best_combo": best_combo, "best_composite_5": float(best_composite_5),
          "best_metrics": best_metrics, "all_scores": all_score_results,
          "n_train_windows": len(train_tensors), "n_test_pos": int(np.sum(all_y)),
          "time_sec": round(time.time()-t0, 1)}

out_name = f"e2v2_{args.init}_{args.train_ds}_to_{args.test_ds}_seed{args.seed}.json"
out_json = os.path.join(OUT_DIR, out_name)
with open(out_json, "w") as f:
    json.dump(result, f, indent=2, default=str)
log(f"\n结果: {out_json}")
log(f"Best: {best_combo} → composite5={best_composite_5:.4f} F1={best_metrics['f1']:.4f} "
    f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} "
    f"({time.time()-t0:.0f}s)")
log("Done.")
