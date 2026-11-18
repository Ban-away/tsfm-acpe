# -*- coding: utf-8 -*-
"""
verify0_condnorm_unsup: 归一化口径 × 检测器监督水平 的 2×2 矩阵
------------------------------------------------------------------
背景：verify0_condnorm_probe 已证——只把归一化从全局 mx/sx 换成逐时刻工况格内 z-score，
      冻结特征上的**监督**探针就从 pooled 0.537/0.536 跳到 0.977/0.974（Δ+0.44）。
      但监督探针（训练用全部带标签窗）与本文方法（仅正常窗做重构）不同监督水平，
      不能直接比较。故本脚本补上**无监督**一列：仅用训练机组正常窗拟合检测器。

2×2 矩阵：
                 无监督（仅正常窗）   监督（全标签窗）
    全局归一化       本脚本             t2_probe_fd00x.py  (0.537/0.536)
    格内归一化       本脚本             verify0_condnorm_probe.py (0.977/0.974)

无监督检测器（3 种，全部仅在训练机组正常窗上拟合）：
  R : PCA50 重构误差
  M : PCA50 空间马氏距离（白化后 L2）
  C : 通道均值向量的标准化 L2 距离
对照实测：f2c G1_mean 5 种子 auc_eq = 0.5954(fd002) / 0.6764(fd004)
"""
import torch, torch.nn as nn, numpy as np, sys, os, time, json, argparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
os.environ["TOKENIZERS_PARALLELISM"] = "false"
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["fd002", "fd004"])
parser.add_argument("--norm", required=True, choices=["global", "cond"])
parser.add_argument("--min_bin_rows", type=int, default=2000)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 30; STR = 30; N_S = 7; CACHE_BS = 32
COND_KEY_ROUND = (0, 2, 0)

fd_num = int(args.dataset[-1])
fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
rows = []
with open(fp) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            rows.append([int(parts[0])] + [float(x) for x in parts[2:5]] + [float(x) for x in parts[5:26]])
df = pd.DataFrame(rows)
eng_col = df.columns[0]; op_cols = list(df.columns[1:4]); sensor_cols_all = list(df.columns[4:])
var = df[sensor_cols_all].var()
good = [c for c in sensor_cols_all if var[c] > 1e-8]

def cond_key(o):
    return tuple(float(x) for x in o)

groups = {}
for eng in df[eng_col].unique():
    g = df[df[eng_col] == eng]
    Xg = np.nan_to_num(g[good].values.astype(np.float32))
    Ov = g[op_cols].values.astype(np.float64)
    Og = np.stack([np.round(Ov[:, i], COND_KEY_ROUND[i]) for i in range(Ov.shape[1])], axis=1)
    n = len(Xg)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
    groups[eng] = (Xg, y, Og)
log(f"FD00{fd_num}: engines={len(groups)}, channels={len(good)}, norm={args.norm}")

gnames = list(groups.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]

all_keys = set()
for g in gnames:
    for k in map(cond_key, groups[g][2]):
        all_keys.add(k)
key2id = {k: i for i, k in enumerate(sorted(all_keys))}
K = len(key2id)

# 训练正常窗的格内统计
acc_sum = np.zeros((K, len(good))); acc_sq = np.zeros((K, len(good))); acc_cnt = np.zeros(K)
for g in train_groups:
    Xg, yg, Og = groups[g]
    m = yg == 0
    kids = np.array([key2id[cond_key(o)] for o in Og[m]])
    Xm = Xg[m]
    for i in range(len(kids)):
        acc_sum[kids[i]] += Xm[i]; acc_sq[kids[i]] += Xm[i] ** 2; acc_cnt[kids[i]] += 1
cnt = np.maximum(acc_cnt, 1)[:, None]
MU = acc_sum / cnt
SD = np.sqrt(np.maximum(acc_sq / cnt - MU ** 2, 0.0)) + 1e-6
g_mx = acc_sum.sum(0) / acc_cnt.sum()
g_sx = np.sqrt(np.maximum(acc_sq.sum(0) / acc_cnt.sum() - g_mx ** 2, 0.0)) + 1e-6
for k, i in key2id.items():
    if acc_cnt[i] < args.min_bin_rows:
        MU[i] = g_mx; SD[i] = g_sx

def build_windows(Xg, yg, Og):
    out = []
    for t in range(W - 1, len(Xg), STR):
        w = Xg[t - W + 1:t + 1].T
        l = 1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0
        kids = np.array([key2id[cond_key(o)] for o in Og[t - W + 1:t + 1]], dtype=int)
        out.append((w, l, kids))
    return out

tr_norm_windows = []
for g in train_groups:
    Xg, yg, Og = groups[g]
    tr_norm_windows += [(w, l, k) for w, l, k in build_windows(Xg, yg, Og) if l == 0]
tr_arr = np.array([w for w, l, k in tr_norm_windows])
n_feat = tr_arr.shape[1]
if n_feat > N_S:
    keep = np.argsort(tr_arr.var(axis=(0, 2)))[-N_S:]
else:
    keep = np.arange(n_feat)
del tr_arr

if args.norm == "cond":
    MU_k = MU[:, keep]; SD_k = SD[:, keep]
else:
    MU_k = np.tile(g_mx[keep], (K, 1)); SD_k = np.tile(g_sx[keep], (K, 1))

def norm_w(w, kids):
    wt = w[keep].T
    return ((wt - MU_k[kids]) / SD_k[kids]).T

tr_items = []
for g in train_groups:
    Xg, yg, Og = groups[g]
    tr_items += build_windows(Xg, yg, Og)
te_items, te_engs = [], []
for g in test_groups:
    Xg, yg, Og = groups[g]
    ws = build_windows(Xg, yg, Og)
    te_items += ws; te_engs += [g] * len(ws)
log(f"windows: train={len(tr_items)}, test={len(te_items)}")

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

log("加载 Chronos-2 (冻结)...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval()

ctx0 = torch.tensor(norm_w(tr_items[0][0], tr_items[0][2]), dtype=torch.float32).cuda()
with torch.no_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=torch.zeros(ctx0.shape[0], dtype=torch.long).cuda())[0].last_hidden_state
N_S_a, _, D_M = h0.shape
del h0; torch.cuda.empty_cache()

def extract(items, name, rng, max_windows=None):
    if max_windows and len(items) > max_windows:
        idx = rng.choice(len(items), max_windows, replace=False)
        items = [items[i] for i in idx]
    feats, ys = [], []
    t0 = time.time()
    for bi in range(0, len(items), CACHE_BS):
        batch = items[bi:bi + CACHE_BS]; B = len(batch)
        ctxs = torch.stack([torch.tensor(norm_w(w, k), dtype=torch.float32) for w, l, k in batch]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        p = h[:, :-2, :].mean(1).reshape(B, N_S_a, D_M)
        feats.append(p.reshape(B, -1).float().cpu().numpy())
        ys.extend([l for w, l, k in batch])
    return np.concatenate(feats), np.array(ys)

rng = np.random.RandomState(42)
F_tr, y_tr = extract(tr_items, 'train', rng, max_windows=30000)
F_te, y_te = extract(te_items, 'test', rng)
log(f"特征: train={F_tr.shape}(pos={y_tr.mean():.1%}) test={F_te.shape}(pos={y_te.mean():.1%})")
del pipe; torch.cuda.empty_cache()

def rank_auc(s, l):
    l = np.asarray(l).astype(int)
    if l.sum() == 0 or (1 - l).sum() == 0:
        return float('nan')
    r = np.argsort(np.argsort(s)); n1 = l.sum()
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(l) - n1)))

te_eng_arr = np.array(te_engs)
def eval_scores(score_te):
    pooled = float(roc_auc_score(y_te, score_te))
    per_unit = {int(u): round(rank_auc(score_te[te_eng_arr == u], y_te[te_eng_arr == u]), 4)
                for u in np.unique(te_eng_arr)}
    eq = float(np.nanmean(list(per_unit.values())))
    return pooled, eq, per_unit

# ===== 无监督：仅正常训练窗拟合 =====
Fn = F_tr[y_tr == 0]
log(f"无监督拟合集: {Fn.shape} (仅正常窗)")

res = {}
pca_u = PCA(n_components=50, random_state=0).fit(Fn)
log(f"PCA50 解释率(仅正常窗): {pca_u.explained_variance_ratio_.sum():.3f}")
R_te = pca_u.inverse_transform(pca_u.transform(F_te))
s_recon = ((F_te - R_te) ** 2).sum(1)
res['R_pca_recon'] = eval_scores(s_recon)[:2]

Zn = pca_u.transform(Fn); sd_z = Zn.std(0) + 1e-6
s_maha = ((pca_u.transform(F_te) / sd_z) ** 2).sum(1)
res['M_maha'] = eval_scores(s_maha)[:2]

chm_n = Fn.reshape(len(Fn), N_S_a, D_M).mean(2)
chm_mu = chm_n.mean(0); chm_sd = chm_n.std(0) + 1e-6
s_chm = (((F_te.reshape(len(F_te), N_S_a, D_M).mean(2) - chm_mu) / chm_sd) ** 2).sum(1)
res['C_chmean_dist'] = eval_scores(s_chm)[:2]

per_unit_R = eval_scores(s_recon)[2]

# ===== 监督（同 verify0_condnorm_probe / t2_probe_fd00x 口径，作自检）=====
pca = PCA(n_components=100, random_state=0).fit(F_tr)
p_tr, p_te = pca.transform(F_tr), pca.transform(F_te)
nv = int(len(p_tr) * 0.1)
val_idx = rng.choice(len(p_tr), nv, replace=False)
tr_mask = np.ones(len(p_tr), bool); tr_mask[val_idx] = False
sc = StandardScaler().fit(p_tr[tr_mask])
best = None
for C in [0.01, 0.1, 1.0]:
    lr = LogisticRegression(max_iter=3000, C=C).fit(sc.transform(p_tr[tr_mask]), y_tr[tr_mask])
    a_val = roc_auc_score(y_tr[~tr_mask], lr.predict_proba(sc.transform(p_tr[~tr_mask]))[:, 1])
    if best is None or a_val > best[0]:
        best = (a_val, C, lr)
_, C_best, lr = best
sup_pooled, sup_eq, _ = eval_scores(lr.predict_proba(sc.transform(p_te))[:, 1])
res['S_supervised_lr'] = (sup_pooled, sup_eq)

MEAS = {"fd002": {"auc_eq": 0.5954, "unified": 0.7017}, "fd004": {"auc_eq": 0.6764, "unified": 0.7280}}[args.dataset]

out = {
    'experiment': f'2x2 matrix: normalization({args.norm}) x detector supervision, {args.dataset}',
    'dataset': args.dataset, 'norm': args.norm,
    'cond_key_round': list(COND_KEY_ROUND), 'n_regimes': K,
    'n_train': int(len(F_tr)), 'n_test': int(len(F_te)),
    'unsupervised': {k: {'pooled': round(v[0], 4), 'equal_weight': round(v[1], 4)} for k, v in res.items() if k[0] != 'S'},
    'supervised_lr': {'pooled': round(sup_pooled, 4), 'equal_weight': round(sup_eq, 4), 'C_best': C_best},
    'per_unit_auc_unsup_recon': per_unit_R,
    'pca50_var_explained_normal_only': round(float(pca_u.explained_variance_ratio_.sum()), 4),
    'measured_reference_f2c_G1': MEAS,
    'note': '无监督一列与本文方法同监督水平（仅正常窗拟合），可直接比较；监督一列作上界参照',
}
json.dump(out, open(f'{OUT}/verify0_condnorm_unsup_{args.dataset}_{args.norm}.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)

log("\n===== 结果（norm=%s, %s）=====" % (args.norm, args.dataset))
for k, v in res.items():
    log(f"  {k:20s} pooled={v[0]:.4f}  eq={v[1]:.4f}")
log(f"  实测 f2c G1: auc_eq={MEAS['auc_eq']:.4f}, unified={MEAS['unified']:.4f}")
log("DONE")
