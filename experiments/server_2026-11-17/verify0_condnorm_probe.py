# -*- coding: utf-8 -*-
"""
verify0_condnorm_probe: FD00x 探针被压到随机的机理检验
------------------------------------------------------------
假说：FD00x 强工况跳变使冻结特征的 PCA 主方差被"工况档间差异"占据，
      故障方向（通道间关系破坏）被淹 → 探针 AUC 落到随机。
检验：唯一改动 = 归一化方式。全局 mx/sx → 逐 timestep 按所属工况格的格内 z-score。
      其余全部与 t2_probe_fd00x.py 完全一致（W=30/STR=30/N_S=7/engine_disjoint_65_35/
      同 seed 42/同 30k 子采样/PCA100+LR(C 网格)）。
对照：t2_probe_fd002.json = 0.5370 / t2_probe_fd004.json = 0.5364（全局归一化）
预期：假说成立 → AUC 显著上升（>0.60）；假说失败 → 与 0.537 持平（工况不是主因）。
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
parser.add_argument("--min_bin_rows", type=int, default=2000,
                    help="格内正常 timestep 少于此数则回退全局统计")
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 30; STR = 30; N_S = 7; CACHE_BS = 32
COND_KEY_ROUND = (0, 2, 0)          # 冻结口径，与 f1_fd00x.py 一致

# ============ 数据加载（与 t2_probe_fd00x.py 一致，额外保留 op setting） ============
fd_num = int(args.dataset[-1])
fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
rows = []
with open(fp) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            eng = int(parts[0])
            op = [float(x) for x in parts[2:5]]      # 注意：26 列文件第 3–5 列才是 setting
            sens = [float(x) for x in parts[5:26]]
            rows.append([eng] + op + sens)
df = pd.DataFrame(rows)
eng_col = df.columns[0]
op_cols = list(df.columns[1:4])
sensor_cols_all = list(df.columns[4:])
var = df[sensor_cols_all].var()
good = [c for c in sensor_cols_all if var[c] > 1e-8]

def cond_key(o):
    """o 已按 COND_KEY_ROUND 逐列舍入，直接转 tuple 作为工况格 id"""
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
log(f"FD00{fd_num}: engines={len(groups)}, channels={len(good)}")

gnames = list(groups.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]

# ============ 工况格字典 ============
all_keys = set()
for g in gnames:
    for k in map(cond_key, groups[g][2]):
        all_keys.add(k)
key2id = {k: i for i, k in enumerate(sorted(all_keys))}
K = len(key2id)
log(f"工况格数 K={K}: {sorted(all_keys)}")

# 训练集正常 timestep 的格内统计
acc_sum = np.zeros((K, len(good))); acc_sq = np.zeros((K, len(good))); acc_cnt = np.zeros(K)
for g in train_groups:
    Xg, yg, Og = groups[g]
    m = yg == 0
    kids = np.array([key2id[cond_key(o)] for o in Og[m]])
    for i in range(len(kids)):
        acc_sum[kids[i]] += Xg[m][i]
        acc_sq[kids[i]] += Xg[m][i] ** 2
        acc_cnt[kids[i]] += 1
cnt = np.maximum(acc_cnt, 1)[:, None]
MU = acc_sum / cnt
VAR = np.maximum(acc_sq / cnt - MU ** 2, 0.0)
SD = np.sqrt(VAR) + 1e-6

# 全局统计（作为回退 + 与原版可比的自检）
g_mx = acc_sum.sum(0) / acc_cnt.sum()
g_sx = np.sqrt(np.maximum(acc_sq.sum(0) / acc_cnt.sum() - g_mx ** 2, 0.0)) + 1e-6

fallback = []
for k, i in key2id.items():
    if acc_cnt[i] < args.min_bin_rows:
        MU[i] = g_mx; SD[i] = g_sx; fallback.append((k, int(acc_cnt[i])))
log(f"格内样本数: " + ", ".join(f"{k}:{int(acc_cnt[key2id[k]])}" for k in sorted(all_keys)))
if fallback:
    log(f"回退全局统计的格（<{args.min_bin_rows} 行）: {fallback}")

# ============ 建窗 ============
def build_windows(Xg, yg, Og):
    out = []
    for t in range(W - 1, len(Xg), STR):
        w = Xg[t - W + 1:t + 1].T                     # (S, W)
        l = 1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0
        kids = np.array([key2id[cond_key(o)] for o in Og[t - W + 1:t + 1]], dtype=int)
        out.append((w, l, kids))
    return out

# 通道选择沿用原版逻辑（基于原始窗口方差，保证单变量）
tr_norm_windows = []
for g in train_groups:
    Xg, yg, Og = groups[g]
    tr_norm_windows += [(w, l, k) for w, l, k in build_windows(Xg, yg, Og) if l == 0]
tr_arr = np.array([w for w, l, k in tr_norm_windows])
n_feat = tr_arr.shape[1]
if n_feat > N_S:
    varw = tr_arr.var(axis=(0, 2))
    keep = np.argsort(varw)[-N_S:]
else:
    keep = np.arange(n_feat)
del tr_arr

MU_k = MU[:, keep]; SD_k = SD[:, keep]     # (K, N_S)

def norm_w(w, kids):
    """逐 timestep 用其所属工况格的训练集均值/标准差标准化"""
    wt = w[keep].T                          # (W, N_S)
    return ((wt - MU_k[kids]) / SD_k[kids]).T   # (N_S, W)

# 探针训练集 / 测试集
tr_items = []
for g in train_groups:
    Xg, yg, Og = groups[g]
    tr_items += build_windows(Xg, yg, Og)
te_items, te_engs = [], []
for g in test_groups:
    Xg, yg, Og = groups[g]
    ws = build_windows(Xg, yg, Og)
    te_items += ws
    te_engs += [g] * len(ws)
log(f"探针 train={len(tr_items)}(pos率={np.mean([l for w,l,k in tr_items]):.1%}), test={len(te_items)}")

# ============ 冻结 Chronos 提特征 ============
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
        ctxs = torch.stack([torch.tensor(norm_w(w, k), dtype=torch.float32)
                            for w, l, k in batch]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        p = h[:, :-2, :].mean(1).reshape(B, N_S_a, D_M)
        feats.append(p.reshape(B, -1).float().cpu().numpy())
        ys.extend([l for w, l, k in batch])
        if (bi // CACHE_BS) % 100 == 0:
            log(f"  {name}: {bi}/{len(items)} ({time.time()-t0:.0f}s)")
    return np.concatenate(feats), np.array(ys)

rng = np.random.RandomState(42)
F_tr, y_tr = extract(tr_items, 'train', rng, max_windows=30000)
F_te, y_te = extract(te_items, 'test', rng)
log(f"特征: train={F_tr.shape}(pos={y_tr.mean():.1%}) test={F_te.shape}(pos={y_te.mean():.1%})")
del pipe; torch.cuda.empty_cache()

# ============ 探针 ============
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

# 通道均值参考（同原版）
chm_tr = F_tr.reshape(len(F_tr), N_S_a, D_M).mean(axis=2)
chm_te = F_te.reshape(len(F_te), N_S_a, D_M).mean(axis=2)
sc2 = StandardScaler().fit(chm_tr[tr_mask])
lr2 = LogisticRegression(max_iter=3000, C=0.1).fit(sc2.transform(chm_tr[tr_mask]), y_tr[tr_mask])
auc_chm = roc_auc_score(y_te, lr2.predict_proba(sc2.transform(chm_te))[:, 1])

BASELINE = {"fd002": {"pooled": 0.5370, "eq": 0.3316, "chm": 0.5041},
            "fd004": {"pooled": 0.5364, "eq": 0.3614, "chm": 0.4916}}[args.dataset]

out = {
    'experiment': f'verify0 cond-norm probe: {args.dataset} (hypothesis test: is FD00x probe floor caused by cross-regime variance dominance?)',
    'single_variable': 'ONLY normalization changed: global mx/sx -> per-timestep in-regime z-score. All else identical to t2_probe_fd00x.py',
    'cond_key_round': list(COND_KEY_ROUND),
    'n_regimes': K,
    'regime_counts': {str(k): int(acc_cnt[key2id[k]]) for k in sorted(all_keys)},
    'fallback_regimes': [str(k) for k, c in fallback],
    'n_train': int(len(F_tr)), 'n_test': int(len(F_te)),
    'test_auc_pooled': round(float(auc_pooled), 4),
    'test_auc_equal_weight': round(auc_eq, 4),
    'channel_mean_auc_pooled': round(float(auc_chm), 4),
    'per_unit_auc': per_unit,
    'pca_var_explained': round(float(pca.explained_variance_ratio_.sum()), 4),
    'C_best': C_best,
    'baseline_global_norm': BASELINE,
    'delta_vs_baseline': {
        'pooled': round(float(auc_pooled) - BASELINE['pooled'], 4),
        'equal_weight': round(auc_eq - BASELINE['eq'], 4),
        'channel_mean': round(float(auc_chm) - BASELINE['chm'], 4),
    },
}
json.dump(out, open(f'{OUT}/verify0_condnorm_{args.dataset}.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)
log(f"\n结果: 格内归一 pooled={auc_pooled:.4f} (基线 {BASELINE['pooled']:.4f}, Δ{auc_pooled-BASELINE['pooled']:+.4f})")
log(f"      等权={auc_eq:.4f} (基线 {BASELINE['eq']:.4f})  通道均值={auc_chm:.4f} (基线 {BASELINE['chm']:.4f})")
log("DONE")
