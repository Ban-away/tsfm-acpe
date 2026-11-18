# -*- coding: utf-8 -*-
"""
f2c_g_arms.py — F2c：FD00x 条件聚合消融（G1-G5，协议§4.3）

臂定义（条件向量构造，全部FiLM调制latent）：
  G1 窗内均值（3维：3个op setting的窗内均值，现状=DS02 D臂同构）
  G2 窗内众数（3维：占优工况格的标准(s1,s2,s3)值——真实经历点，非虚构插值点）
  G3 逐token（per-token FiLM作用于encoder hidden，条件按样本→token插值）
  G4 两段常数（6维：前半均值∥后半均值）
  G5 频率编码（6维：窗口内6工况格的占比向量）
参考G0=no-FiLM=既有clean FD002/FD004结果（引用不重跑）

协议红线：engine_disjoint_65_35 / W=STR=30 / EP200 / BS16 / N_S=7 / P95先验 /
majority标签 / train-only归一化 / 逐机组AUC等权汇总（禁止跨机组合并）
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, sys, io, os, time, json, argparse, glob
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["fd002", "fd004"])
parser.add_argument("--arm", required=True, choices=["G1_mean", "G2_mode", "G3_token", "G4_2seg", "G5_freq"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--norm", default="global", choices=["global", "cond"], help="输入端归一化: global=主协议mx/sx; cond=逐时刻工况格内z-score")
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 30; STR = 30; EP = 200; BS = 16
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
PRIMARY_PCT = 95
N_S = 7
COND_DIMS = {"G1_mean": 3, "G2_mode": 3, "G3_token": 3, "G4_2seg": 6, "G5_freq": 6}

# ============ 数据加载（含op settings与工况格） ============
fd_num = int(args.dataset[-1])
fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
rows = []
with open(fp) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            eng = int(parts[0])
            op = [float(x) for x in parts[2:5]]
            sens = [float(x) for x in parts[5:26]]
            rows.append([eng] + op + sens)
df = pd.DataFrame(rows)
eng_col = df.columns[0]
op_cols = list(df.columns[1:4])
sensor_cols_all = list(df.columns[4:])
var = df[sensor_cols_all].var()
good = [c for c in sensor_cols_all if var[c] > 1e-8]

groups = {}
for eng in df[eng_col].unique():
    g = df[df[eng_col] == eng]
    Xg = np.nan_to_num(g[good].values.astype(np.float32))
    Opg = g[op_cols].values.astype(np.float32)
    n = len(Xg)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
    groups[eng] = (Xg, y, Opg)
log(f"FD00{fd_num}: engines={len(groups)}, sensors={len(good)}")

# 工况格（§1.2冻结口径：round(s1,0),round(s2,2),round(s3,0)）
def cell_key(op_row):
    return (round(float(op_row[0]), 0), round(float(op_row[1]), 2), round(float(op_row[2]), 0))

# 窗口构造（带每窗条件原料）
def build_windows(Xg, yg, Opg):
    ws, ls, cond_raw, modes, freqs = [], [], [], [], []
    n = len(Xg)
    for t in range(W - 1, n, STR):
        win_op = Opg[t - W + 1:t + 1]  # (W, 3)
        keys = [cell_key(r) for r in win_op]
        ws.append(Xg[t - W + 1:t + 1].T)  # (S, W)
        ls.append(1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0)
        cond_raw.append(win_op.mean(axis=0))  # G1: (3,)
        # 众数格
        from collections import Counter
        ck = Counter(keys).most_common(1)[0][0]
        modes.append(np.array(ck, dtype=np.float32))  # G2: (3,)
        # 频率向量（格id需全局统一）
        freqs.append(keys)  # 存key列表，后面转id
    return ws, ls, np.array(cond_raw), np.array(modes), freqs

gnames = list(groups.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]

# 全局格表（从训练集收集，按出现频次排序）
train_keys_counter = {}
for g in train_groups:
    Xg, yg, Opg = groups[g]
    for i in range(len(Opg)):
        k = cell_key(Opg[i])
        train_keys_counter[k] = train_keys_counter.get(k, 0) + 1
CELLS = sorted(train_keys_counter, key=train_keys_counter.get, reverse=True)
CELL_ID = {k: i for i, k in enumerate(CELLS)}
log(f"工况格({len(CELLS)}): {CELLS}")

def keys_to_freq(keys):
    v = np.zeros(len(CELLS), dtype=np.float32)
    for k in keys:
        v[CELL_ID[k]] += 1
    return v / len(keys)

# 训练/验证/测试窗口
tr_items, va_items = [], []
for g in train_groups:
    Xg, yg, Opg = groups[g]
    ws, ls, cr, md, fq = build_windows(Xg, yg, Opg)
    items = [(w, l, c, m, keys_to_freq(f), f) for w, l, c, m, f in zip(ws, ls, cr, md, fq)]
    tr_items += [(it) for it in items if it[1] == 0]
nv = int(len(tr_items) * 0.15)
va_items = tr_items[len(tr_items) - nv:]; tr_items = tr_items[:len(tr_items) - nv]
te_items, te_engs = [], []
for g in test_groups:
    Xg, yg, Opg = groups[g]
    ws, ls, cr, md, fq = build_windows(Xg, yg, Opg)
    items = [(w, l, c, m, keys_to_freq(f), f) for w, l, c, m, f in zip(ws, ls, cr, md, fq)]
    te_items += items; te_engs += [g] * len(items)
log(f"Split: engine_disjoint_65_35 | train(norm)={len(tr_items)} val={len(va_items)} test={len(te_items)} (anomaly={sum(x[1] for x in te_items)})")

# 传感器选择+归一化（train-only）
tr_arr = np.array([x[0] for x in tr_items])
n_feat = tr_arr.shape[1]
if n_feat > N_S:
    varw = tr_arr.var(axis=(0, 2))
    keep = np.argsort(varw)[-N_S:]
    def sel(w): return w[keep]
else:
    keep = np.arange(n_feat)
    def sel(w): return w
tr_sel = np.array([sel(x[0]) for x in tr_items])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6

# 条件归一化统计
def make_cond(item, arm):
    """item: (w, l, c_raw(3), mode(3), freq(6), keys)"""
    if arm == "G1_mean":
        return item[2]
    if arm == "G2_mode":
        return item[3]
    if arm == "G4_2seg":
        # 用keys重建前后半均值（从原始op？简化：用freq无法重建——直接在build时存）
        return item[6] if len(item) > 6 else item[2]  # placeholder，见下方修正
    if arm == "G5_freq":
        return item[4]
    return item[2]

# G4需要前后半均值——重构build流程（把per-window op矩阵也存下）
# 简化：重新构建带G4的条目
def build_items(g_list):
    out = []
    for g in g_list:
        Xg, yg, Opg = groups[g]
        n = len(Xg)
        for t in range(W - 1, n, STR):
            win_op = Opg[t - W + 1:t + 1]
            keys = [cell_key(r) for r in win_op]
            from collections import Counter
            ck = Counter(keys).most_common(1)[0][0]
            w = Xg[t - W + 1:t + 1].T
            l = 1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0
            out.append(dict(
                w=w, l=l,
                c1=win_op.mean(axis=0).astype(np.float32),
                c2=np.array(ck, dtype=np.float32),
                c4=np.concatenate([win_op[:W // 2].mean(axis=0), win_op[W // 2:].mean(axis=0)]).astype(np.float32),
                c5=keys_to_freq(keys),
                op_series=win_op.astype(np.float32),  # (W,3) G3用
            ))
    return out

tr_items = [x for x in build_items(train_groups) if x["l"] == 0]
nv = int(len(tr_items) * 0.15)
va_items = tr_items[len(tr_items) - nv:]; tr_items = tr_items[:len(tr_items) - nv]
te_items = build_items(test_groups)
for i, g in enumerate(test_groups):
    pass
# te_engs重建
te_engs = []
for g in test_groups:
    Xg, yg, Opg = groups[g]
    nw = len(range(W - 1, len(Xg), STR))
    te_engs += [g] * nw

ARM = args.arm
CD = COND_DIMS[ARM]
cond_key = {"G1_mean": "c1", "G2_mode": "c2", "G4_2seg": "c4", "G5_freq": "c5", "G3_token": "c1"}[ARM]

# 条件归一化统计（train-only）
tr_conds = np.array([x[cond_key] for x in tr_items])
cm = tr_conds.mean(axis=0); cs = tr_conds.std(axis=0) + 1e-6
# G3的逐样本条件归一化（用同一统计）
if ARM == "G3_token":
    tr_ops = np.concatenate([x["op_series"] for x in tr_items])
    om = tr_ops.mean(axis=0); osd = tr_ops.std(axis=0) + 1e-6

if args.norm == "cond":
    # ==== 格内归一化统计（train-only, 仅正常窗；唯一改动点） ====
    _acc = {}
    for _x in tr_items:
        _w = sel(_x["w"]); _ops = _x["op_series"]
        for _t in range(W):
            _k = cell_key(_ops[_t]); _v = _w[:, _t].astype(np.float64)
            if _k in _acc:
                _s = _acc[_k]; _s[0] += _v; _s[1] += _v * _v; _s[2] += 1
            else:
                _acc[_k] = [_v, _v * _v, 1]
    _kids = list(_acc.keys())
    _MU = np.array([_acc[k][0] / _acc[k][2] for k in _kids])
    _SD = np.array([np.sqrt(np.maximum(_acc[k][1] / _acc[k][2] - (_acc[k][0] / _acc[k][2]) ** 2, 0.0)) for k in _kids]) + 1e-6
    _KID = {k: i for i, k in enumerate(_kids)}
    log(f"[cond-norm] K={len(_kids)} 各格timestep={[int(_acc[k][2]) for k in _kids]}")
    _miss = 0
    def prep_window(x):
        global _miss
        _wt = sel(x["w"]).T
        _ids = np.empty(W, dtype=int)
        for _i, _o in enumerate(x["op_series"]):
            _k = cell_key(_o)
            if _k in _KID:
                _ids[_i] = _KID[_k]
            else:
                _ids[_i] = -1
        _m = _ids < 0
        if _m.any():
            _miss += int(_m.sum()); _ids[_m] = 0
        return ((_wt - _MU[_ids]) / _SD[_ids]).T
else:
    def prep_window(x):
        return (sel(x["w"]) - mx[:, None]) / sx[:, None]

train_t = [torch.tensor(prep_window(x), dtype=torch.float32) for x in tr_items]
val_t = [torch.tensor(prep_window(x), dtype=torch.float32) for x in va_items]
test_t = [torch.tensor(prep_window(x), dtype=torch.float32) for x in te_items]
test_labels = np.array([x["l"] for x in te_items])
test_eng_arr = np.array(te_engs)

def get_cond(x):
    if ARM == "G3_token":
        return torch.tensor((x["op_series"] - om) / osd, dtype=torch.float32)  # (W,3)
    return torch.tensor((x[cond_key] - cm) / cs, dtype=torch.float32)

train_cond = [get_cond(x) for x in tr_items]
val_cond = [get_cond(x) for x in va_items]

# ============ 模型 ============
torch.manual_seed(args.seed); np.random.seed(args.seed)
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IN(nn.Module):
    def forward(self, x, ls=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, ls): return x

class HeadFiLM(nn.Module):
    """G1/G2/G4/G5：FiLM调制pooled latent"""
    def __init__(self, ns, dm, w, lat, cond_dim):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        p = h[:, :-2, :].mean(1).reshape(B, self.ns, self.dm); f = p.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        g, b = self.film(cond).chunk(2, dim=-1)
        z = z * (1 + g) + b
        return self.re(self.fl(z).reshape(B, self.ns, self.dm)), mu, lv

class HeadTok(nn.Module):
    """G3：per-token FiLM作用于encoder hidden（池化前）"""
    def __init__(self, ns, dm, w, lat, cond_dim=3):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.film_tok = nn.Linear(cond_dim, dm * 2)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond_tok):
        # h: (B*ns, L, dm); cond_tok: (B, L, cond_dim)
        B = h.shape[0] // self.ns
        g, b = self.film_tok(cond_tok).chunk(2, dim=-1)  # (B, L, dm)
        g = g.repeat_interleave(self.ns, dim=0); b = b.repeat_interleave(self.ns, dim=0)
        h = h * (1 + g) + b
        p = h[:, :-2, :].mean(1).reshape(B, self.ns, self.dm); f = p.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        return self.re(self.fl(z).reshape(B, self.ns, self.dm)), mu, lv

log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IN())
pipe.model.train()
ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, L_tok, D_M = h0.shape
log(f"N_S={N_S_a} L_tok={L_tok} D_M={D_M}")

if ARM == "G3_token":
    head = HeadTok(N_S_a, D_M, W, LATENT).cuda()
else:
    head = HeadFiLM(N_S_a, D_M, W, LATENT, CD).cuda()

opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]

def cond_to_tok(op_norm, L):
    """(W,3)归一化条件→(L,3) token级（线性插值+2个special token重复末值）"""
    x = torch.tensor(op_norm, dtype=torch.float32).T.unsqueeze(0)  # (1,3,W)
    n_data = L - 2
    y = F.interpolate(x, size=n_data, mode='linear', align_corners=True)[0].T  # (n_data,3)
    pad = y[-1:].repeat(2, 1)
    return torch.cat([y, pad], dim=0)  # (L,3)

t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    head.train(); pipe.model.train()
    for bi in range(0, len(perm), BS):
        idxp = perm[bi:bi + BS]; B = len(idxp)
        ctxs = torch.stack([train_t[i] for i in idxp]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            if ARM == "G3_token":
                ct = torch.stack([cond_to_tok(train_cond[i].numpy(), L_tok) for i in idxp]).cuda()
                xh, mu, lv = head(h, ct)
            else:
                conds = torch.stack([train_cond[i] for i in idxp]).cuda()
                xh, mu, lv = head(h, conds)
            r = F.l1_loss(xh, ctxs, reduction='none').sum((1, 2)).mean()
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()
            loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep + 1) % 50 == 0:
        log(f"Ep {ep + 1}: {loss.item():.4f} ({time.time() - t0:.0f}s)")

pipe.model.eval(); head.eval()

def score_window(x, c):
    with torch.no_grad():
        h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        if ARM == "G3_token":
            ct = cond_to_tok(c.numpy(), L_tok).unsqueeze(0).cuda()
            xh, _, _ = head(h, ct)
        else:
            xh, _, _ = head(h, c.unsqueeze(0).cuda())
        return float(((x.cuda() - xh) ** 2).mean().item())

vs = np.array([score_window(val_t[i], val_cond[i]) for i in range(len(val_t))])
scores = np.array([score_window(test_t[i], get_cond(x)) for i, x in enumerate(te_items)])
scores = np.nan_to_num(scores)

# 逐机组AUC（等权汇总，红线§4.4）
def rank_auc(s, l):
    l = np.asarray(l).astype(int)
    if l.sum() == 0 or (1 - l).sum() == 0: return float('nan')
    r = np.argsort(np.argsort(s))
    n1 = l.sum()
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(l) - n1)))

per_unit_auc = {}
for u in np.unique(test_eng_arr):
    m = test_eng_arr == u
    per_unit_auc[int(u)] = round(rank_auc(scores[m], test_labels[m]), 4)
valid_aucs = [v for v in per_unit_auc.values() if not np.isnan(v)]
auc_eq = float(np.mean(valid_aucs))  # 等权汇总

pr = average_precision_score(test_labels, scores)
auc_pooled = roc_auc_score(test_labels, scores)
all_thr = {}; primary = None
for pv in [80, 85, 90, 93, 95, 97, 99]:
    thr = np.percentile(vs, pv)
    pred = (scores > thr).astype(int)
    f1 = f1_score(test_labels, pred, zero_division=0)
    prec = precision_score(test_labels, pred, zero_division=0)
    rec = recall_score(test_labels, pred, zero_division=0)
    fpr = float(np.mean(scores[test_labels == 0] > thr)) if (test_labels == 0).sum() > 0 else 0
    s = (f1 + pr + auc_eq + prec + (1 - fpr)) / 5
    all_thr[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4),
                         "recall": round(float(rec), 4), "fpr": round(fpr, 4), "score": round(float(s), 4)}
    if pv == PRIMARY_PCT:
        primary = {"f1": round(float(f1), 4), "pr_auc": round(float(pr), 4), "auc": round(auc_eq, 4),
                   "precision": round(float(prec), 4), "recall": round(float(rec), 4), "fpr": round(fpr, 4),
                   "score": round(float(s), 4), "threshold": f"P{PRIMARY_PCT}(fixed a-priori)",
                   "auc_note": "auc为逐机组等权汇总(协议红线§4.4)，pooled={}".format(round(auc_pooled, 4))}

result = {
    "experiment": f"F2c condition aggregation ablation: {ARM} on {args.dataset}",
    "arm": ARM, "dataset": args.dataset, "seed": args.seed,
    "cond_def": {"G1_mean": "窗内均值(3维)", "G2_mode": "众数格标准值(3维)", "G3_token": "逐token FiLM on hidden",
                 "G4_2seg": "前半∥后半均值(6维)", "G5_freq": "6格频率向量(6维)"}[ARM],
    "protocol": {"split": "engine_disjoint_65_35", "W": W, "EP": EP, "BS": BS, "n_sensors": N_S_a,
                 "threshold": f"P{PRIMARY_PCT} a-priori", "n_train_windows": len(tr_items), "n_test": len(te_items),
                 "cells": [list(c) for c in CELLS]},
    "primary": primary,
    "threshold_free": {"pr_auc": round(float(pr), 4), "auc_equal_weight": round(auc_eq, 4),
                       "auc_pooled_DO_NOT_REPORT": round(auc_pooled, 4)},
    "per_unit_auc": per_unit_auc,
    "all_thresholds": all_thr,
    "time": round(time.time() - t0, 1),
}
tag = f"f2c_{ARM}_{args.dataset}_s{args.seed}"
if args.norm != "global":
    tag += f"_{args.norm}"
with open(f"{OUT}/{tag}.json", "w") as f:
    json.dump(result, f, indent=2)
log(f"PRIMARY(P{PRIMARY_PCT}): score={primary['score']:.4f} AUC_eq={auc_eq:.4f} pooled={auc_pooled:.4f}")
log(f"Saved: {tag}.json")
log("DONE")
