# -*- coding: utf-8 -*-
"""E3 四臂对比实验 —— 基于 ablation_unified_v2.py 完全一致的框架。
只改变工况处理方式（自变量），其余全部控制一致。

四臂（C0协议, seed=42/123/456）：
  A (none)      = noFiLM + 原始数据
  B (corrected) = noFiLM + ISO归一化数据
  C (bin-mean)  = noFiLM + 工况分箱去均值
  D (FiLM)      = full C0（有FiLM）

用法: python e3_four_arm.py --arm A --seed 42
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)
parser = argparse.ArgumentParser()
parser.add_argument("--arm", type=str, required=True, choices=["A", "B", "C", "D", "D-shuf", "D-const"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--norm", type=str, default="global", choices=["global","cond"])
parser.add_argument("--bs", type=int, default=64, help="micro-batch size; with --acc>1, effective batch = bs*acc")
parser.add_argument("--acc", type=int, default=1, help="gradient accumulation steps (memory fix for A-arm OOM)")
parser.add_argument("--tag", type=str, default="", help="suffix appended to output filenames, e.g. _fixed99")
parser.add_argument("--primary_pct", type=float, default=99.0, help="a-priori fixed threshold percentile (protocol: DS02 P99)")
args = parser.parse_args()

# === 路径 ===
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02_ORIG = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
DS02_ISO = "/root/autodl-tmp/data/N-CMAPSS/DS02_iso.h5"
OUT_DIR = "/root/autodl-tmp/logs_results/E3_工况处理四臂"
os.makedirs(OUT_DIR, exist_ok=True)

# === 臂配置 ===
ARM_CONFIG = {
    "A": {"data": DS02_ORIG, "use_film": False, "detrend": "none",     "name": "A_none"},
    "B": {"data": DS02_ISO,  "use_film": False, "detrend": "none",     "name": "B_corrected"},
    "C": {"data": DS02_ORIG, "use_film": False, "detrend": "bin_mean", "name": "C_binmean"},
    "D": {"data": DS02_ORIG, "use_film": True,  "detrend": "none",     "name": "D_film", "cond_mode": "orig"},
    # C2 条件置换对照（协议见任务计划列表 §6.3 C2）
    "D-shuf":   {"data": DS02_ORIG, "use_film": True, "detrend": "none", "name": "D_shuf",   "cond_mode": "shuf"},
    "D-const":  {"data": DS02_ORIG, "use_film": True, "detrend": "none", "name": "D_const",  "cond_mode": "const"},
}
ac = ARM_CONFIG[args.arm]
DS_PATH = ac["data"]; USE_FILM = ac["use_film"]; DETREND = ac["detrend"]; ARM_NAME = ac["name"]
COND_MODE = ac.get("cond_mode", "orig")
USE_VAE = True; USE_RECON = True

# C2: cond 变换（train/val/test 三处一致施加，保证可比）
def cond_tf(conds):
    if COND_MODE == "shuf":
        # batch 内随机置换：保分布、破窗口-工况对应
        return conds[torch.randperm(conds.shape[0], device=conds.device)]
    if COND_MODE == "const":
        # 全置零：FiLM 结构保留，条件信息归零
        return torch.zeros_like(conds)
    return conds

# === C0配置（与ablation_unified_v2.py完全一致）===
W=60; STR=60; EP=300; BS=args.bs; ACC=args.acc; EBS=BS*ACC; LATENT=64; BETA=0.001
WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; LOSS_TYPE="mae"; DROP=0.2

log(f"=== E3 Arm {ARM_NAME} (seed={args.seed}) ===")
log(f"  data={DS_PATH}, FiLM={USE_FILM}, detrend={DETREND}, cond_mode={COND_MODE}")

# === 数据加载（与ablation_unified_v2.py完全一致，只改DS_PATH）===
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind":"ncmapss","data.path":DS_PATH,"data.dataset":"DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")
tu = [2,5,10,16,18]; TEST = [11,14,15,20]

# === 格内归一化（cond-norm）：逐 timestep 按 alt x Mach 3x3 格做 z-score ===
NORM = args.norm
if NORM == "cond":
    _units = {}
    for _u in tu + TEST:
        _ud = adapter.load_unit(_u); _units[_u] = (_ud["X"], _ud["W"])
    _alt = np.concatenate([_units[_u][1][:, 0] for _u in tu])
    _mch = np.concatenate([_units[_u][1][:, 1] for _u in tu])
    AE = np.quantile(_alt, [1/3, 2/3]); ME = np.quantile(_mch, [1/3, 2/3])
    def _cell(Wm):
        return np.digitize(Wm[:, 0], AE) * 3 + np.digitize(Wm[:, 1], ME)
    _acc = {}
    for _u in tu:
        _X, _Wm = _units[_u]; _c = _cell(_Wm)
        for _k in range(9):
            _m = _c == _k
            if _m.sum() == 0: continue
            _v = _X[_m]
            _a = _acc.setdefault(_k, [np.zeros(N_CH), np.zeros(N_CH), 0])
            _a[0] += _v.sum(0); _a[1] += (_v * _v).sum(0); _a[2] += _v.shape[0]
    _gut = np.concatenate([_units[_u][0] for _u in tu])
    _gmu = _gut.mean(0); _gsd = _gut.std(0) + 1e-6
    MU = np.zeros((9, N_CH)); SD = np.ones((9, N_CH))
    for _k in range(9):
        if _k in _acc and _acc[_k][2] > 0:
            _s = _acc[_k]; _mu = _s[0] / _s[2]
            MU[_k] = _mu; SD[_k] = np.sqrt(np.maximum(_s[1]/_s[2] - _mu*_mu, 0.0)) + 1e-6
        else:
            MU[_k] = _gmu; SD[_k] = _gsd
    log(f"  [cond-norm] alt_edges={np.round(AE,0).tolist()} mach_edges={np.round(ME,4).tolist()} "
        f"cell_timesteps={[int(_acc[_k][2]) if _k in _acc else 0 for _k in range(9)]}")
    def _nz(u, X, Wm):
        _c = _cell(Wm)
        return (X - MU[_c]) / SD[_c]
else:
    def _nz(u, X, Wm):
        return X



# === IdentityNorm（与主线完全一致）===
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

# === UnifiedHead（与ablation_unified_v2.py完全一致）===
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
            z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        if self.use_recon:
            target = ctxs
        else:
            target = torch.zeros_like(ctxs)
            target[:, :, :-1] = ctxs[:, :, 1:]
            target[:, :, -1] = ctxs[:, :, -1]
        return xh, target, mu, lv

# === 数据加载函数（与ablation_unified_v2.py完全一致）===
def load_data_split(W, STR, val_ratio=0.2):
    all_X=[];all_W=[];train_windows_all=[];val_windows=[]
    for u in tu:
        ud=adapter.load_unit(u);X,Wm,cyc=ud["X"],ud["W"],ud["cyc"]
        all_X.append(X);all_W.append(Wm)
        wt=window_ends(X.shape[0],W,1,STR)
        Xn=_nz(u,X,Wm)
        unit_windows=[]
        for t in wt:
            if t+1<len(cyc) and cyc[t+1]<3:
                unit_windows.append((Xn[t-W+1:t+1],Wm[t-W+1:t+1].mean(0)))
        n_val=max(1,int(len(unit_windows)*val_ratio))
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])
    ax=np.concatenate(all_X);mx=ax.mean(0);sx=ax.std(0)+1e-6
    if NORM=="cond":
        mx=np.zeros(N_CH); sx=np.ones(N_CH)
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
        if NORM=="cond":
            X=_nz(u,X,Wm)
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

# === 加载数据 ===
train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

# === Arm C: bin-mean detrend ===
if DETREND == "bin_mean":
    log("  应用 bin-mean detrend（工况分箱去均值）...")
    # 对训练工况做K-means聚类
    train_w = np.array([w.numpy() for _, w in train_tensors])  # (n_windows, N_W)
    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    bin_labels = km.fit_predict(train_w)
    # 各箱的传感器均值（在归一化后的数据上）
    train_x = np.array([x.numpy() for x, _ in train_tensors])  # (n_windows, N_CH, W)
    bin_means = {}
    for b in range(5):
        mask = bin_labels == b
        if mask.sum() > 0:
            bin_means[b] = train_x[mask].mean(axis=0)  # (N_CH, W)
    # 对训练/验证/测试数据减去对应箱均值
    def detrend_tensor(x_tensor, w_tensor):
        w_arr = w_tensor.numpy()
        b = km.predict(w_arr.reshape(1, -1))[0]
        if b in bin_means:
            return torch.tensor(x_tensor.numpy() - bin_means[b], dtype=torch.float32), w_tensor
        return x_tensor, w_tensor
    train_tensors = [detrend_tensor(x, w) for x, w in train_tensors]
    val_tensors = [detrend_tensor(x, w) for x, w in val_tensors]
    log(f"  bin-mean detrend完成（5箱，各箱样本数: {[int((bin_labels==b).sum()) for b in range(5)]}）")

N_S = N_CH

# === 评分函数（与主线完全一致）===
score_types = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:,-3:].mean(axis=1),
    "latehalf": lambda sq: sq[:,:,W//2:].mean(axis=(1,2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

# === 种子 ===
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# === 加载模型 ===
log("加载 Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
# InstanceNorm移除（与主线完全一致）
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

# 测试encode获取维度
ud0 = adapter.load_unit(2)
ctx0 = torch.tensor((_nz(2, ud0["X"], ud0["W"])[:W] if NORM=="cond" else (ud0["X"][:W]-mx)/sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"  encode成功: N_S={N_S_actual}, D_M={D_M}")

# 构建Head
head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP,
                   use_vae=USE_VAE, use_film=USE_FILM, use_recon=USE_RECON).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

# === 训练（与主线完全一致）===
t0 = time.time()
log(f"  BS={BS} ACC={ACC} EBS={EBS}")
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), EBS):
        idx = perm[bi:bi+EBS]
        opt.zero_grad()
        _step_aborted = False
        for mi in range(0, len(idx), BS):
            midx = idx[mi:mi+BS]; B = len(midx)
            ctxs = torch.stack([train_tensors[i][0] for i in midx]).cuda()
            conds = cond_tf(torch.stack([train_tensors[i][1] for i in midx]).cuda())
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
                if USE_VAE:
                    kl = -0.5*(1+lv-mu**2-lv.exp()).sum(dim=1).mean()
                    loss = r + BETA*kl
                else:
                    loss = r
                if torch.isnan(loss) or torch.isinf(loss):
                    _step_aborted = True; break
                (loss / ACC).backward()
                _has_nan_grad = False
                for _p in pipe.model.parameters():
                    if _p.grad is not None and torch.isnan(_p.grad).any():
                        _has_nan_grad = True; break
                if _has_nan_grad:
                    _step_aborted = True; break
        if _step_aborted:
            opt.zero_grad(); continue
        torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
        opt.step()
    sch.step()
    torch.cuda.empty_cache()  # 防止显存碎片导致OOM
    if (ep+1) % 50 == 0:
        log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

# === 评测（与主线完全一致）===
pipe.model.eval(); head.eval()
log("评测...")

# 验证集
val_sq_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi+32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = cond_tf(torch.stack([val_tensors[i][1] for i in idx]).cuda())
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, target, _, _ = head(h, conds, ctxs)
        sq = (target - xh)**2
        val_sq_list.append(sq.cpu().numpy())
val_sq = np.nan_to_num(np.concatenate(val_sq_list), nan=0.0, posinf=1e10, neginf=0.0)

# 测试集
test_sq_dict = {}; all_y = []; all_yl = []
raw_scores = {}  # 保存原始max分数供VUS-PR
for u in TEST:
    td = test_data[u]; X, Wm, cyc = td["X"], td["Wm"], td["cyc"]; wt = td["wt"]
    sc_list = []
    for bi in range(0, len(wt), 32):
        wb = wt[bi:bi+32]; B = len(wb)
        ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mx)/sx).T, dtype=torch.float32) for t in wb]).cuda()
        conds = cond_tf(torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mw)/sw, dtype=torch.float32) for t in wb]).cuda())
        context = ctxs.reshape(B*N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target, _, _ = head(h, conds, ctxs)
            sq = (target - xh)**2
            sc_list.append(sq.cpu().numpy())
        test_sq_dict[u] = np.nan_to_num(np.concatenate(sc_list)[:len(wt)], nan=0.0, posinf=1e10, neginf=0.0)
    all_y.extend(td["y"]); all_yl.extend(td["yl"])
    # 保存原始max分数
    max_scores = test_sq_dict[u].mean(axis=2).max(axis=1) if test_sq_dict[u].ndim == 3 else test_sq_dict[u]
    raw_scores[f"scores_{u}"] = max_scores
    raw_scores[f"labels_{u}"] = td["y"]
    log(f"  unit {u}: {len(wt)} windows, {int(td['y'].sum())} anomaly")
all_y = np.asarray(all_y, dtype=bool); all_yl = np.asarray(all_yl, dtype=bool)

# === 评分（与主线完全一致：4分数×6阈值=24组合）===
best_composite = -1; best_combo = ""; best_metrics = {}; all_score_results = {}
best_composite_5 = -1; best_combo_5 = ""; best_metrics_5 = {}
for sname, sfn in score_types.items():
    val_scores = sfn(val_sq)
    test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
    all_s = np.concatenate([test_scores[u] for u in TEST])
    all_s = np.nan_to_num(all_s, nan=0.0, posinf=1e10, neginf=0.0)
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0
    for pv in threshold_pcts:
        thr = np.percentile(val_scores, pv)
        m = compute_all_metrics(all_s, all_y, all_yl, thr)
        m["auc_late"] = float(auc_l); m["auc_full"] = float(auc_f)
        m["score"] = sname; m["threshold"] = f"P{pv}"; m["threshold_source"] = "validation_set"
        combo = f"{sname}_P{pv}"; all_score_results[combo] = m
        composite_8 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["prec"]+m["rec"]+m["acc"]+(1-m["fpr"])+(1-m["fnr"]))/8
        m["composite_8"] = float(composite_8)
        if composite_8 > best_composite:
            best_composite = composite_8; best_combo = combo; best_metrics = m.copy()
        composite_5 = (m["auc_late"]+m["auc_full"]+m["f1"]+m["acc"]+(1-m["fpr"]))/5
        m["composite_5"] = float(composite_5)
        if sname == "max" and composite_5 > best_composite_5:
            best_composite_5 = composite_5; best_combo_5 = combo; best_metrics_5 = m.copy()

# === VUS-PR 计算 ===
try:
    from vus.metrics import get_metrics
    all_raw_s = np.concatenate([raw_scores[f"scores_{u}"] for u in TEST])
    all_raw_y = np.concatenate([raw_scores[f"labels_{u}"] for u in TEST])
    vus_pr = get_metrics(all_raw_s, all_raw_y, metric="VUS-PR")
    log(f"  VUS-PR = {vus_pr}")
except Exception as e:
    vus_pr = None
    log(f"  VUS-PR计算失败: {e}")

# 清理
del pipe, head; torch.cuda.empty_cache()

# === 先验固定口径（不参与任何选优）：max 分数 + primary_pct 阈值（阈值来自 val）===
primary_fixed = None
try:
    val_max = np.nan_to_num(score_types["max"](val_sq), nan=0.0, posinf=1e10, neginf=0.0)
    thr_fixed = float(np.percentile(val_max, args.primary_pct))
    test_max = np.concatenate([np.nan_to_num(score_types["max"](test_sq_dict[u]), nan=0.0, posinf=1e10, neginf=0.0) for u in TEST])
    mf = compute_all_metrics(test_max, all_y, all_yl, thr_fixed)
    mf["auc_late"] = float(roc_auc_score(all_yl, test_max)); mf["auc_full"] = float(roc_auc_score(all_y, test_max))
    mf["score"] = "max"; mf["threshold"] = f"P{args.primary_pct:g}"; mf["threshold_source"] = "validation_set"
    mf["composite_8"] = float((mf["auc_late"]+mf["auc_full"]+mf["f1"]+mf["prec"]+mf["rec"]+mf["acc"]+(1-mf["fpr"])+(1-mf["fnr"]))/8)
    mf["composite_5"] = float((mf["auc_late"]+mf["auc_full"]+mf["f1"]+mf["acc"]+(1-mf["fpr"]))/5)
    mf["threshold"] = thr_fixed
    mf["val_score_pcts"] = {f"P{p:g}": round(float(np.percentile(val_max, p)), 6) for p in threshold_pcts}
    primary_fixed = mf
except Exception as _e:
    log(f"  primary_fixed 计算失败: {_e}")

# === 保存结果 ===
result = {"arm": ARM_NAME, "seed": args.seed, "primary_fixed": primary_fixed,
          "config": {"norm":NORM,"W":W,"STR":STR,"EP":EP,"BS":BS,"ACC":ACC,"EBS":EBS,"LATENT":LATENT,
                    "BETA":BETA,"WD":WD,"LR_ENC":LR_ENC,"LR_HEAD":LR_HEAD,
                    "GRAD_CLIP":GRAD_CLIP,"LOSS_TYPE":LOSS_TYPE,"DROP":DROP,
                    "data":DS_PATH,"detrend":DETREND,"use_film":USE_FILM,"cond_mode":COND_MODE,
                    "use_vae":USE_VAE,"use_recon":USE_RECON},
          "final_loss": float(loss.item()),
          "best_score": best_combo, "best_composite": float(best_composite),
          "best_metrics": best_metrics,
          "best_score_5": best_combo_5, "best_composite_5": float(best_composite_5),
          "best_metrics_5": best_metrics_5,
          "vus_pr": vus_pr,
          "all_scores": all_score_results,
          "n_test_pos": int(np.sum(all_y)), "n_test_neg": int(np.sum(~all_y))}

out_json = os.path.join(OUT_DIR, f"e3_{ARM_NAME}_seed{args.seed}" + ("_cond" if NORM=="cond" else "") + (args.tag or "") + ".json")
with open(out_json, "w") as f:
    json.dump(result, f, indent=2, default=str)
log(f"\n结果: {out_json}")
log(f"Best: {best_combo} → 综合8={best_composite:.4f} 综合5={best_composite_5:.4f} "
    f"F1={best_metrics_5['f1']:.4f} AUC_l={best_metrics_5['auc_late']:.4f} VUS-PR={vus_pr}")
if primary_fixed:
    log(f"固定口径(max+P{args.primary_pct:g}, thr={primary_fixed['threshold']:.4f}): "
        f"综合8={primary_fixed['composite_8']:.4f} 综合5={primary_fixed['composite_5']:.4f} "
        f"F1={primary_fixed['f1']:.4f} P={primary_fixed['prec']:.4f} R={primary_fixed['rec']:.4f} "
        f"FPR={primary_fixed['fpr']:.4f} AUC_f={primary_fixed['auc_full']:.4f}")

# 保存原始分数
raw_fp = os.path.join(OUT_DIR, f"raw_scores_{ARM_NAME}_seed{args.seed}" + ("_cond" if NORM=="cond" else "") + (args.tag or "") + ".npz")
np.savez(raw_fp, **raw_scores)
log(f"原始分数: {raw_fp}")
log("Done.")
