# -*- coding: utf-8 -*-
"""
T2-FD00x: 可检测性探针(冻结Chronos池化特征监督上限) — 上界预测器验证点2/3
特征: F2c主协议口径(W=30, N_S=7高方差通道, engine_disjoint_65_35, mx/sx=正常训练窗)
探针: PCA100+LR(C网格, 10%val选C); train=训练机组全部带标签窗(上界语义)
对照实测: f2c G1_mean 5种子(FD002 0.7017/FD004 0.7280 unified, auc_eq 0.5954/0.6764)
"""
import torch, torch.nn as nn, numpy as np, sys, os, time, json, argparse
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from collections import Counter
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
os.environ["TOKENIZERS_PARALLELISM"] = "false"
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True, choices=["fd002", "fd004"])
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 30; STR = 30
N_S = 7
CACHE_BS = 32

# ==== 数据加载(与f2c_g_arms.py一致) ====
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
    n = len(Xg)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
    groups[eng] = (Xg, y)
log(f"FD00{fd_num}: engines={len(groups)}")

gnames = list(groups.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]

def build_windows(Xg, yg):
    out = []
    for t in range(W - 1, len(Xg), STR):
        w = Xg[t - W + 1:t + 1].T  # (S, W)
        l = 1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0
        out.append((w, l))
    return out

# 正常训练窗(归一化统计与f2c一致)
tr_norm_windows = []
for g in train_groups:
    Xg, yg = groups[g]
    tr_norm_windows += [(w, l) for w, l in build_windows(Xg, yg) if l == 0]
tr_arr = np.array([w for w, l in tr_norm_windows])
n_feat = tr_arr.shape[1]
if n_feat > N_S:
    varw = tr_arr.var(axis=(0, 2))
    keep = np.argsort(varw)[-N_S:]
    def sel(w): return w[keep]
else:
    keep = np.arange(n_feat)
    def sel(w): return w
tr_sel = np.array([sel(w) for w, l in tr_norm_windows])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6

# 探针训练集: 训练机组全部带标签窗(上界语义)
tr_items = []
for g in train_groups:
    Xg, yg = groups[g]
    tr_items += build_windows(Xg, yg)
te_items, te_engs = [], []
for g in test_groups:
    Xg, yg = groups[g]
    ws = build_windows(Xg, yg)
    te_items += ws
    te_engs += [g] * len(ws)
log(f"探针train={len(tr_items)}(pos率={np.mean([l for w,l in tr_items]):.1%}), test={len(te_items)}")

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

ctx0 = torch.tensor((sel(tr_items[0][0]) - mx[:, None]) / sx[:, None], dtype=torch.float32).cuda()
gid0 = torch.zeros(ctx0.shape[0], dtype=torch.long).cuda()
with torch.no_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
log(f"N_S={N_S_a} D_M={D_M}")
del h0; torch.cuda.empty_cache()

def extract(items, name, rng, max_windows=None):
    if max_windows and len(items) > max_windows:
        idx = rng.choice(len(items), max_windows, replace=False)
        items = [items[i] for i in idx]
    feats, ys = [], []
    t0 = time.time()
    for bi in range(0, len(items), CACHE_BS):
        batch = items[bi:bi + CACHE_BS]; B = len(batch)
        ctxs = torch.stack([torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32)
                            for w, l in batch]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        p = h[:, :-2, :].mean(1).reshape(B, N_S_a, D_M)
        feats.append(p.reshape(B, -1).float().cpu().numpy())
        ys.extend([l for w, l in batch])
        if (bi // CACHE_BS) % 200 == 0:
            log(f"  {name}: {bi}/{len(items)} ({time.time()-t0:.0f}s)")
    return np.concatenate(feats), np.array(ys)

rng = np.random.RandomState(42)
F_tr, y_tr = extract(tr_items, 'train', rng, max_windows=30000)
F_te, y_te = extract(te_items, 'test', rng)
log(f"特征: train={F_tr.shape}(pos={y_tr.mean():.1%}) test={F_te.shape}(pos={y_te.mean():.1%})")
del pipe; torch.cuda.empty_cache()

log("探针: PCA100 + LR...")
pca = PCA(n_components=100, random_state=0).fit(F_tr)
p_tr, p_te = pca.transform(F_tr), pca.transform(F_te)
log(f"PCA100方差解释率: {pca.explained_variance_ratio_.sum():.3f}")
nv = int(len(p_tr) * 0.1)
val_idx = rng.choice(len(p_tr), nv, replace=False)
tr_mask = np.ones(len(p_tr), bool); tr_mask[val_idx] = False
sc = StandardScaler().fit(p_tr[tr_mask])
best = None
for C in [0.01, 0.1, 1.0]:
    lr = LogisticRegression(max_iter=3000, C=C).fit(sc.transform(p_tr[tr_mask]), y_tr[tr_mask])
    a_val = roc_auc_score(y_tr[~tr_mask], lr.predict_proba(sc.transform(p_tr[~tr_mask]))[:, 1])
    log(f"  C={C}: val AUC={a_val:.4f}")
    if best is None or a_val > best[0]:
        best = (a_val, C, lr)
_, C_best, lr = best
proba = lr.predict_proba(sc.transform(p_te))[:, 1]
auc_pooled = roc_auc_score(y_te, proba)

def rank_auc(s, l):
    l = np.asarray(l).astype(int)
    if l.sum() == 0 or (1 - l).sum() == 0:
        return float('nan')
    r = np.argsort(np.argsort(s))
    n1 = l.sum()
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(l) - n1)))
te_eng_arr = np.array(te_engs)
per_unit = {}
for u in np.unique(te_eng_arr):
    m = te_eng_arr == u
    per_unit[int(u)] = round(rank_auc(proba[m], y_te[m]), 4)
auc_eq = float(np.nanmean(list(per_unit.values())))

# 通道均值参考
chm_tr = F_tr.reshape(len(F_tr), N_S_a, D_M).mean(axis=2)
chm_te = F_te.reshape(len(F_te), N_S_a, D_M).mean(axis=2)
sc2 = StandardScaler().fit(chm_tr[tr_mask])
lr2 = LogisticRegression(max_iter=3000, C=0.1).fit(sc2.transform(chm_tr[tr_mask]), y_tr[tr_mask])
auc_chm = roc_auc_score(y_te, lr2.predict_proba(sc2.transform(chm_te))[:, 1])

out = {
    'experiment': f'T2 probe: {args.dataset} frozen-feature supervised ceiling',
    'protocol': 'W=30/N_S=7/engine_disjoint_65_35/mx-sx正常训练窗(与f2c一致)',
    'probe': 'PCA100+LR(C网格, 10%val选C); train=训练机组全部带标签窗(30k子采样)',
    'n_train': int(len(F_tr)), 'n_test': int(len(F_te)),
    'test_auc_pooled': round(float(auc_pooled), 4),
    'test_auc_equal_weight': round(auc_eq, 4),
    'channel_mean_auc_pooled': round(float(auc_chm), 4),
    'per_unit_auc': per_unit,
    'pca_var_explained': round(float(pca.explained_variance_ratio_.sum()), 4),
    'C_best': C_best,
    'reference_measured': 'f2c G1_mean 5种子(FD002/FD004): unified 0.7017/0.7280, auc_eq 0.5954/0.6764',
    'pair_residual_probe': '不适用(FD00x无SENSOR/MODEL配对结构)',
}
json.dump(out, open(f'{OUT}/t2_probe_{args.dataset}.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)
log(f"\n结果: pooled={auc_pooled:.4f}, 等权={auc_eq:.4f}, 通道均值={auc_chm:.4f}")
log("DONE")
