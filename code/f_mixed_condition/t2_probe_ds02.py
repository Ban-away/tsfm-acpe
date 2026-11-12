# -*- coding: utf-8 -*-
"""
T2-DS02: 可检测性探针(冻结Chronos池化特征的监督上限) — 上界预测器验证点1
特征: DS02四臂主协议口径(W=60, adapter全部N_CH通道, mx/sx=训练机组全行)
探针: PCA100+LR(C网格0.01/0.1/1.0, 10%验证选C), 训练=训练机组全部带标签窗
     (上界语义: 监督+全数据 vs 方法的仅正常重构训练)
对照实测: e3_D_film 5种子(unified 0.9221, AUC见JSON)
"""
import torch, numpy as np, sys, os, time, json
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.stdout.reconfigure(encoding='utf-8')
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
OUT = "/root/autodl-tmp/logs_results"
W = 60; STR = 60
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
CACHE_BS = 16

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
import torch.nn as nn

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

log("加载数据...")
cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 训练机组全部窗口+标签; 测试机组全部窗口+标签
def unit_windows_all(u):
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    y = (wt + 1) >= t_s
    return X, Wm, wt, y

train_units_data = {u: unit_windows_all(u) for u in TU}
test_units_data = {u: unit_windows_all(u) for u in TEST}

# 归一化(与e3一致: 训练机组全部行)
ax = np.concatenate([train_units_data[u][0] for u in TU])
mx = ax.mean(0); sx = ax.std(0) + 1e-6
log(f"N_CH={N_CH}, 训练行={ax.shape[0]}")

log("加载 Chronos-2 (冻结)...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval()

ctx0 = torch.tensor(((train_units_data[TU[0]][0][:W] - mx) / sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.no_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S, _, D_M = h0.shape
log(f"N_S={N_S} L D_M={D_M}")
del h0; torch.cuda.empty_cache()

def extract(units_data, name, max_windows=None, rng=None):
    feats, ys, us = [], [], []
    t0 = time.time()
    all_items = []
    for u, (X, Wm, wt, y) in units_data.items():
        for t, yy in zip(wt, y):
            all_items.append((u, X, t, yy))
    if max_windows and len(all_items) > max_windows:
        idx = rng.choice(len(all_items), max_windows, replace=False)
        all_items = [all_items[i] for i in idx]
    for bi in range(0, len(all_items), CACHE_BS):
        batch = all_items[bi:bi + CACHE_BS]; B = len(batch)
        ctxs = torch.stack([torch.tensor(((X[t - W + 1:t + 1] - mx) / sx).T, dtype=torch.float32)
                            for u, X, t, yy in batch]).cuda()
        context = ctxs.reshape(B * N_S, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        p = h[:, :-2, :].mean(1).reshape(B, N_S, D_M)
        feats.append(p.reshape(B, -1).float().cpu().numpy())
        ys.extend([yy for u, X, t, yy in batch])
        us.extend([u for u, X, t, yy in batch])
        if (bi // CACHE_BS) % 100 == 0:
            log(f"  {name}: {bi}/{len(all_items)} ({time.time()-t0:.0f}s)")
    return np.concatenate(feats), np.array(ys), np.array(us)

rng = np.random.RandomState(42)
F_tr, y_tr, _ = extract(train_units_data, 'train(子采样30k)', max_windows=30000, rng=rng)
F_te, y_te, u_te = extract(test_units_data, 'test')
log(f"特征: train={F_tr.shape}(pos={y_tr.mean():.1%}) test={F_te.shape}(pos={y_te.mean():.1%})")

del pipe; torch.cuda.empty_cache()

# ==== 探针 ====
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

# 逐机组等权
def rank_auc(s, l):
    l = np.asarray(l).astype(int)
    if l.sum() == 0 or (1 - l).sum() == 0:
        return float('nan')
    r = np.argsort(np.argsort(s))
    n1 = l.sum()
    return float((r[l == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(l) - n1)))
per_unit = {}
for u in np.unique(u_te):
    m = u_te == u
    per_unit[int(u)] = round(rank_auc(proba[m], y_te[m]), 4)
auc_eq = float(np.nanmean(list(per_unit.values())))

# 通道均值28维参考(边际统计上限, 与aero_diag D3b同构)
chm_te = F_te.reshape(len(F_te), N_S, D_M).mean(axis=2)
chm_tr = F_tr.reshape(len(F_tr), N_S, D_M).mean(axis=2)
sc2 = StandardScaler().fit(chm_tr[tr_mask])
lr2 = LogisticRegression(max_iter=3000, C=0.1).fit(sc2.transform(chm_tr[tr_mask]), y_tr[tr_mask])
auc_chm = roc_auc_score(y_te, lr2.predict_proba(sc2.transform(chm_te))[:, 1])
log(f"通道均值{N_S}维+LR: test pooled AUC={auc_chm:.4f}")

out = {
    'experiment': 'T2 probe: DS02 frozen-feature supervised ceiling',
    'protocol': 'W=60主协议窗口, mx/sx=训练机组全行(与e3一致), N_CH通道全保留',
    'probe': 'PCA100+LR(C=grid, 10%val选C); train=训练机组30k子采样带标签窗(监督上界语义)',
    'n_train': int(len(F_tr)), 'n_test': int(len(F_te)),
    'test_auc_pooled': round(float(auc_pooled), 4),
    'test_auc_equal_weight': round(auc_eq, 4),
    'channel_mean_auc_pooled': round(float(auc_chm), 4),
    'per_unit_auc': per_unit,
    'pca_var_explained': round(float(pca.explained_variance_ratio_.sum()), 4),
    'C_best': C_best,
    'reference_measured': 'e3_D_film 5种子: unified 0.9221±0.0083 (AUC见per-seed JSON)',
    'pair_residual_probe': '不适用(DS02无SENSOR/MODEL配对结构)',
}
json.dump(out, open(f'{OUT}/t2_probe_ds02.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)
log(f"\n结果: pooled AUC={auc_pooled:.4f}, 等权AUC={auc_eq:.4f}, 通道均值={auc_chm:.4f}")
log("DONE")
