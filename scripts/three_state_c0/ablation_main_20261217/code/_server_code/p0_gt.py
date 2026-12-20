# -*- coding: utf-8 -*-
"""
P0缺口实验：freeze + random_init + Petrobras，全部用C0协议。
与chronos_universal_val.py代码级一致，只改模型加载方式。

3GPU分配（消融完成后启动）：
  GPU0: freeze       — Chronos-2冻结编码器(lr_enc=0)
  GPU1: random_init  — Chronos-2架构但随机权重
  GPU2: petrobras    — Chronos-2+C0在Petrobras数据上训练
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score, average_precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument("--tag", type=str, default="")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--exp", type=str, required=True,
                    choices=["freeze","freeze_train","random_init","finetune"])
parser.add_argument("--ep", type=int, default=300)
parser.add_argument("--train-windows", type=int, default=0)
parser.add_argument("--lr-enc", type=float, default=1e-3)
parser.add_argument("--lr-head", type=float, default=5e-3)
parser.add_argument("--head-clip", action="store_true")
parser.add_argument("--dataset", type=str, default="DS02")
parser.add_argument("--no-film", action="store_true")
parser.add_argument("--c-dim", type=int, default=4)
parser.add_argument("--no-vae", action="store_true")
parser.add_argument("--concat", action="store_true")
parser.add_argument("--anomaly", type=str, default="drift")
parser.add_argument("--amp", type=float, default=1.0)
args = parser.parse_args()
if not args.tag:
    args.tag = f"{args.exp}_s{args.seed}"

RES = "/root/autodl-tmp/code/runs/full_validation"
RESULTS_FILE = f"{RES}/p0_gt_{args.tag}.json"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"

# C0配置（与主线完全一致）
W=60; STR=60; EP=args.ep; BS=64; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=args.lr_enc; LR_HEAD=args.lr_head; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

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
# UnifiedHead（与主线完全一致）
# ============================================================
class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film=True, use_vae=True, concat=False):
        super().__init__()
        enc_dim = ns * dm
        self.use_vae = use_vae; self.concat = concat
        in_dim = enc_dim + (cond_dim if concat else 0)
        self.to_mu = nn.Linear(in_dim, lat)
        self.to_logvar = nn.Linear(in_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.use_film = use_film
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        if self.concat:
            flat = torch.cat([flat, cond], dim=-1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        if self.use_vae:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else:
            z = mu; lv = torch.zeros_like(lv)
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

# ============================================================
# 数据加载（与主线完全一致）
# ============================================================
def load_data_split_ncmapss(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"][:,:N_W],ud["cyc"]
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
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"][:,:N_W],ud["cyc"]
        wt=np.array([t for t in window_ends(X.shape[0],W,1,STR) if t>=W])
        lab=label_row(labels_df,u);t_s=int(lab.t_s_row)-ud["first_row"]
        test_data[u]={"X":X,"Wm":Wm,"cyc":cyc,"t_s":t_s,
                      "y":(wt+1)>=t_s,"yl":(wt+1)>=(t_s+0.5*(len(X)-t_s)),"ye":((wt+1)>=t_s)&((wt+1)<(t_s+0.5*(len(X)-t_s))),"wt":wt}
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

score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

# ============================================================
# N-CMAPSS DS02（与主线完全一致）
# ============================================================
# 工业燃机数据（口径与主线C0一致：max/验证P99/paper5_full）
# ============================================================
import pandas as pd, glob
GT_DIR = "/root/autodl-tmp/data/gt_industrial"
ANOMALY = args.anomaly; AMP = args.amp
def window_ends(T, W, H, stride): return np.arange(W-1, T-H-1, stride)

def _load_uci525():
    fs = sorted(glob.glob(f"{GT_DIR}/uci525/gt_20*.csv"))
    dfs = [pd.read_csv(f) for f in fs]
    SENS = ["TIT","TAT","CDP","GTEP","AFDP","TEY"]; COND = ["AT","AP","AH"]
    tr = pd.concat(dfs[:4], ignore_index=True); te = dfs[4].reset_index(drop=True)
    return (tr[SENS].values.astype(np.float32), tr[COND].values.astype(np.float32),
            te[SENS].values.astype(np.float32), te[COND].values.astype(np.float32), SENS, COND)

def _load_mendeley():
    df = pd.ExcelFile(f"{GT_DIR}/mendeley/Revised_Data_Turbine.xlsx", engine="openpyxl").parse("Filtered")
    rp = pd.to_numeric(df["Real power"], errors="coerce"); ff = pd.to_numeric(df["Gas fuel flow"], errors="coerce")
    df = df[(rp>100)&(ff>0)].reset_index(drop=True)
    SENS = ["Turbine temperature T5 #1","Turbine temperature T5 #2","Turbine temperature T5 #3",
            "Turbine Exhaust temperature T7 (Average)","Gas fuel pressure 1","Gas fuel flow","Real power"]
    COND = ["Compressor inlet air temp. (T1)","Real power"]
    X = df[SENS].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    Wm = df[COND].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    n = len(X); ntr = int(n*0.75)
    return X[:ntr], Wm[:ntr], X[ntr:], Wm[ntr:], SENS, COND

def _load_zenodo():
    xl = pd.ExcelFile(f"{GT_DIR}/zenodo/Data_repositry.xlsx", engine="openpyxl")
    frames = []
    for sh in xl.sheet_names:
        d = xl.parse(sh)
        # cols: [Code, Sr#, AmbientTemp, DewPoint, Humidity, GenMW, MWAR, ApparentKVA, AmbientPressure]
        sens = d.iloc[:, 5:8].apply(pd.to_numeric, errors="coerce")
        cond = d.iloc[:, [2, 3, 4, 8]].apply(pd.to_numeric, errors="coerce")
        frames.append((np.nan_to_num(sens.values.astype(np.float32)),
                       np.nan_to_num(cond.values.astype(np.float32))))
    Xtr = np.concatenate([frames[0][0], frames[1][0]], axis=0)
    Wtr = np.concatenate([frames[0][1], frames[1][1]], axis=0)
    Xte, Wte = frames[2]
    SENS = ["GenMW", "MWAR", "ApparentKVA"]
    COND = ["AmbientTemp", "DewPoint", "Humidity", "AmbientPressure"]
    return Xtr, Wtr, Xte, Wte, SENS, COND

if args.dataset == "uci525":
    Xtr,Wtr,Xte,Wte,SENS,COND = _load_uci525()
elif args.dataset == "mendeley":
    Xtr,Wtr,Xte,Wte,SENS,COND = _load_mendeley()
elif args.dataset == "zenodo":
    Xtr,Wtr,Xte,Wte,SENS,COND = _load_zenodo()
else:
    raise ValueError("dataset must be uci525/mendeley/zenodo")
N_CH = len(SENS); N_W = len(COND)
TEST = [0]
log(f"GT {args.dataset}: N_CH={N_CH} N_W={N_W} train_rows={len(Xtr)} test_rows={len(Xte)} anomaly={ANOMALY} amp={AMP}")

# train_only 标准化
mx = Xtr.mean(0); sx = Xtr.std(0)+1e-6; mw = Wtr.mean(0); sw = Wtr.std(0)+1e-6
# 训练域窗口 + val_ratio 0.2
wt_tr = window_ends(len(Xtr), W, 1, STR)
unit_windows = [(Xtr[t-W+1:t+1], Wtr[t-W+1:t+1].mean(0)) for t in wt_tr]
n_val = max(1, int(len(unit_windows)*0.2))
val_windows = unit_windows[-n_val:]; train_windows = unit_windows[:-n_val]
train_tensors = [(torch.tensor(((x-mx)/sx).T, dtype=torch.float32), torch.tensor((w-mw)/sw, dtype=torch.float32)) for x,w in train_windows]
val_tensors = [(torch.tensor(((x-mx)/sx).T, dtype=torch.float32), torch.tensor((w-mw)/sw, dtype=torch.float32)) for x,w in val_windows]
if args.train_windows > 0 and args.train_windows < len(train_tensors):
    _idx = np.random.RandomState(args.seed).permutation(len(train_tensors))[:args.train_windows]
    train_tensors = [train_tensors[i] for i in _idx]
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

# 合成异常注入（仅测试段）
rng = np.random.RandomState(args.seed)
t_s = int(len(Xte)*0.3)
Xte_inj = Xte.copy()
sig = sx  # 健康std
anom_sens = [0,1,2]  # 前3个气路传感器
span = len(Xte) - t_s
ramp = np.zeros(len(Xte))
ramp[t_s:] = np.linspace(0, 1, span)
for c in anom_sens:
    if c >= N_CH: continue
    if ANOMALY == "drift":
        Xte_inj[t_s:, c] += AMP * sig[c] * ramp[t_s:]
    elif ANOMALY == "bias":
        Xte_inj[t_s:, c] += AMP * sig[c]
    elif ANOMALY == "gain":
        Xte_inj[t_s:, c] *= (1 + AMP*0.1)
    elif ANOMALY == "stuck":
        Xte_inj[t_s:, c] = Xte_inj[t_s, c]
wt_te = np.array([t for t in window_ends(len(Xte), W, 1, STR) if t>=W])
test_data = {0: {"X":Xte_inj, "Wm":Wte, "cyc":np.arange(len(Xte)), "t_s":t_s,
    "y":(wt_te+1)>=t_s, "yl":(wt_te+1)>=(t_s+0.5*(len(Xte)-t_s)),
    "ye":((wt_te+1)>=t_s)&((wt_te+1)<(t_s+0.5*(len(Xte)-t_s))), "wt":wt_te}}
N_S = N_CH
EXP_NAME = f"{args.exp}_c0"

# ============================================================
# 种子 + 模型加载
# ============================================================
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# InstanceNorm移除（与主线完全一致）
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.')
        parent = pipe.model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
log("InstanceNorm已移除")

# ===== 根据实验类型修改模型 =====
if args.exp in ("freeze", "freeze_train"):
    # 冻结编码器：不传encoder参数给optimizer
    for p in pipe.model.parameters():
        p.requires_grad = False
    if args.exp == "freeze":
        pipe.model.eval()  # eval模式：dropout关闭（标准迁移学习）
        log("编码器已冻结 + eval模式（dropout关闭）")
    else:
        pipe.model.train()  # train模式：dropout激活（控制变量对比）
        log("编码器已冻结 + train模式（dropout激活，控制变量）")
    LR_ENC_ACTUAL = 0
elif args.exp == "random_init":
    # 随机初始化：重新初始化所有权重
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
    log("模型权重已随机初始化（Xavier）")
    LR_ENC_ACTUAL = LR_ENC
else:
    LR_ENC_ACTUAL = LR_ENC

pipe.model.train() if args.exp not in ("freeze",) else None
# freeze_train保持train模式，freeze保持eval模式

# 测试encode获取维度
ctx0 = torch.tensor(((Xtr[:W]-mx)/sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"encode成功: N_S={N_S_actual}, D_M={D_M}")

# 构建Head
head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP, use_film=(not args.no_film), use_vae=(not args.no_vae), concat=args.concat).cuda()

# 优化器
if args.exp == "freeze":
    # 只优化head
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
else:
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC_ACTUAL},
                             {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# ============================================================
# 训练（与主线完全一致）
# ============================================================
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    if args.exp not in ("freeze",):
        pipe.model.train()
    head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi+BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h, conds)
            if LOSS_TYPE == "mae":
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            elif LOSS_TYPE == "huber":
                r = nn.functional.smooth_l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            else:
                r = nn.functional.mse_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
            loss = r + BETA*kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
            if args.head_clip:
                torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP)
            opt.step()
    sch.step()
    if (not torch.isfinite(loss)) or loss.item() > 1e6:
        log(f"DIVERGED at ep {ep+1}: loss={loss.item()}")
        with open(RESULTS_FILE + ".diverged", "w") as f:
            f.write(f"seed={args.seed} ep={ep+1} loss={loss.item()}\n")
        sys.exit(3)
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# ============================================================
# 评测（与主线完全一致）
# ============================================================
pipe.model.eval()  # 所有实验评测时都用eval模式
head.eval()
log("开始评测...")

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
        xh, _, _ = head(h, conds)
        sq = (ctxs - xh)**2
        val_sq_list.append(sq.cpu().numpy())
val_sq = np.concatenate(val_sq_list)

# 测试集
test_sq_dict = {}; all_y = []; all_yl = []; all_ye = []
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
            xh, _, _ = head(h, conds)
            sq = (ctxs - xh)**2
            sc_list.append(sq.cpu().numpy())
    test_sq_dict[u] = np.concatenate(sc_list)[:len(wt)]
    all_y.extend(td["y"]); all_yl.extend(td["yl"]); all_ye.extend(td["ye"])
all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool); all_ye = np.asarray(all_ye, dtype=bool)

# 评分（与主线完全一致：4分数×6阈值=24组合）
best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
best_composite_5 = -1; best_combo_5 = ""; best_metrics_5 = {}
for sname, sfn in score_types.items():
    val_scores = sfn(val_sq)
    test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
    all_s = np.concatenate([test_scores[u] for u in TEST])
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
        m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
        combo = f"{sname}_P{pv}"; all_score_results[combo] = m
        composite_8 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
        m["composite_8"] = float(composite_8)
        if composite_8 > best_composite:
            best_composite = composite_8; best_combo = combo; best_metrics = m.copy()
        composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite_5"] = float(composite_5)
        m["paper5"] = float((m["f1"]+m["pr_auc"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        m["paper5_full"] = float((m["f1"]+m["pr_auc_full"]+m["auc_late"]+m["prec"]+(1-m["fpr"]))/5)
        if sname == "max" and composite_5 > best_composite_5:
            best_composite_5 = composite_5; best_combo_5 = combo; best_metrics_5 = m.copy()

_max_s = np.concatenate([score_types["max"](test_sq_dict[u]) for u in TEST])
np.savez(RESULTS_FILE.replace(".json", ".npz"), scores=_max_s, y=all_y, ye=all_ye, yl=all_yl)
del pipe, head; torch.cuda.empty_cache()

# 保存结果
result = {"exp": args.exp, "config": {"W":W,"STR":STR,"EP":EP,"BS":BS,"LATENT":LATENT,
          "BETA":BETA,"WD":WD,"LR_ENC":LR_ENC_ACTUAL,"LR_HEAD":LR_HEAD,
          "GRAD_CLIP":GRAD_CLIP,"LOSS_TYPE":LOSS_TYPE,"DROP":DROP,"seed":args.seed,
          "train_windows":len(train_tensors),"head_clip":bool(args.head_clip),"dataset":args.dataset,"use_film":(not args.no_film),"no_vae":args.no_vae,"concat":args.concat},
          "final_loss": float(loss.item()),
          "best_score": best_combo, "best_composite": float(best_composite),
          "best_metrics": best_metrics,
          "best_score_5": best_combo_5, "best_composite_5": float(best_composite_5), "all_score_results": all_score_results,
          "best_metrics_5": best_metrics_5,
          "all_scores": all_score_results,
          "threshold_source": "validation_set",
          "n_test_pos": int(np.sum(all_y)), "n_test_neg": int(np.sum(~all_y))}

all_results = {}
if os.path.exists(RESULTS_FILE):
    with open(RESULTS_FILE) as f:
        all_results = json.load(f)
all_results[EXP_NAME] = result

with open(RESULTS_FILE, "w") as f:
    json.dump(all_results, f, indent=2, default=str)

log(f"\n=> {EXP_NAME}:")
log(f"   8指标: {best_combo}(val) 综合={best_composite:.4f} "
    f"F1={best_metrics['f1']:.4f} FPR={best_metrics['fpr']:.4f} "
    f"AUC_l={best_metrics['auc_late']:.4f} AUC_f={best_metrics['auc_full']:.4f} "
    f"acc={best_metrics['acc']:.4f}")
log(f"   5指标: {best_combo_5}(val) 综合={best_composite_5:.4f} "
    f"F1={best_metrics_5['f1']:.4f} FPR={best_metrics_5['fpr']:.4f} "
    f"AUC_l={best_metrics_5['auc_late']:.4f}")
log(f"   TP={best_metrics['TP']} FP={best_metrics['FP']} FN={best_metrics['FN']} TN={best_metrics['TN']} "
    f"n_pos={int(np.sum(all_y))} n_neg={int(np.sum(~all_y))} ({time.time()-t0:.0f}s)")
log(f"DONE")
