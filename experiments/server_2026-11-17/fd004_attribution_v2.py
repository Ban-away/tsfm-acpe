# -*- coding: utf-8 -*-
"""fd004_attribution.py — B1: FD004归因分解（复刻clean_runner FD004协议 + 逐窗口dump）

协议与clean_runner.py --dataset fd004完全一致（W30/EP200/BS16/P95先验/发动机不相交65_35/训练集归一化）；
差异：dump测试段每窗口 score/label/engine/end_cycle/op_settings(3)，供离线归因分解
（AUC分解维度：工况×机组×逐发动机难度；FD004 txt无故障模式列——2种故障模式文献有述但未标注，如实记录）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 30; STR = W; EP = 200; BS = 16
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
PRIMARY_PCT = 95
N_S = 7  # 对齐归档clean FD004协议（W30/N7）

# ============ 数据加载（含op settings与cycle） ============
fp = "/root/autodl-tmp/data/C-MAPSS/train_FD004.txt"
rows = []
with open(fp) as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            eng = int(parts[0]); cyc = int(parts[1])
            op = [float(x) for x in parts[2:5]]
            sens = [float(x) for x in parts[5:26]]
            rows.append([eng, cyc] + op + sens)
df = pd.DataFrame(rows)
eng_col, cyc_col = df.columns[0], df.columns[1]
op_cols = list(df.columns[2:5])
sensor_cols_all = list(df.columns[5:])
var = df[sensor_cols_all].var()
good = [c for c in sensor_cols_all if var[c] > 1e-8]

groups = {}
for eng in df[eng_col].unique():
    g = df[df[eng_col] == eng]
    Xg = np.nan_to_num(g[good].values.astype(np.float32))
    Opg = g[op_cols].values.astype(np.float32)
    Cyg = g[cyc_col].values.astype(int)
    n = len(Xg)
    y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
    groups[eng] = (Xg, y, Opg, Cyg)
log(f"FD004 engines={len(groups)}, sensors(方差过滤后)={len(good)}")

# ============ 按组构窗 + meta（engine/end_cycle/op_end） ============
def build_windows_with_meta(Xg, yg, Opg, Cyg):
    ws, ls, meta = [], [], []
    for t in range(W - 1, len(Xg), STR):
        ws.append(Xg[t - W + 1:t + 1].T)
        ls.append(1 if yg[t - W + 1:t + 1].sum() > W // 2 else 0)
        meta.append((int(Opg[t][0]), int(Opg[t][1]), int(Opg[t][2])))
    return ws, ls, meta

all_gw = {}
for eng, (Xg, yg, Opg, Cyg) in groups.items():
    ws, ls, meta = build_windows_with_meta(Xg, yg, Opg, Cyg)
    if len(ws) > 0:
        all_gw[eng] = (ws, ls, meta)

gnames = list(all_gw.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]
split_mode = "engine_disjoint_65_35"

tr_items = []
for g in train_groups:
    ws, ls, meta = all_gw[g]
    tr_items += [(w, l) for w, l in zip(ws, ls) if l == 0]
nv = int(len(tr_items) * 0.15)
tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
te_w, te_meta, te_eng = [], [], []
for g in test_groups:
    ws, ls, meta = all_gw[g]
    te_w += list(zip(ws, ls)); te_meta += meta; te_eng += [g] * len(ws)

log(f"Split: {split_mode} | train(norm)={len(tr_w)} val(norm)={len(va_w)} test={len(te_w)} "
    f"(anomaly={sum(l for _, l in te_w)}, test_engines={len(test_groups)})")

# ============ 传感器选择 + 训练集归一化（同clean_runner） ============
tr_arr = np.array([w for w, _ in tr_w])
n_feat = tr_arr.shape[1]
if n_feat > N_S:
    varw = tr_arr.var(axis=(0, 2))
    keep = np.argsort(varw)[-N_S:]
    def sel(w): return w[keep]
else:
    keep = np.arange(n_feat)
    def sel(w): return w
tr_sel = np.array([sel(w) for w, _ in tr_w])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6

train_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in tr_w]
val_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in va_w]
test_t = [torch.tensor((sel(w) - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _ in te_w]
test_labels = np.array([l for _, l in te_w])

# ============ 训练（同clean_runner架构） ============
torch.manual_seed(args.seed); np.random.seed(args.seed)
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IN(nn.Module):
    def forward(self, x, ls=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, ls): return x

class Head(nn.Module):
    def __init__(self, ns, dm, w, lat):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
    def forward(self, h):
        B = h.shape[0] // self.ns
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
N_S_a, _, D_M = h0.shape
log(f"N_S={N_S_a} D_M={D_M}")
head = Head(N_S_a, D_M, W, LATENT).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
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
            xh, mu, lv = head(h)
            r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum((1, 2)).mean()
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

def score_set(ts):
    out = []
    with torch.no_grad():
        for x in ts:
            h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            out.append(float(((x.cuda() - xh) ** 2).mean().item()))
    return np.nan_to_num(np.array(out))

vs = score_set(val_t)
scores = score_set(test_t)

# ============ B1核心：逐窗口dump ============
te_eng_arr = np.array(te_eng)
te_op_arr = np.array(te_meta)  # (n, 3)
np.savez(f"{OUT}/fd004_attr_v2_s{args.seed}.npz",
         scores=scores, labels=test_labels, engines=te_eng_arr, ops=te_op_arr,
         val_scores=vs,
         keep_sensors=np.array(good)[keep] if n_feat > N_S else np.array(good))
log(f"Dumped fd004_attr_v2_s{args.seed}.npz: {len(scores)} windows, {len(test_groups)} engines")

# ============ 标准clean输出（交叉核对用） ============
pr = average_precision_score(test_labels, scores)
auc = roc_auc_score(test_labels, scores)
all_thr = {}; primary = None
for pv in [80, 85, 90, 93, 95, 97, 99]:
    thr = np.percentile(vs, pv)
    pred = (scores > thr).astype(int)
    f1 = f1_score(test_labels, pred, zero_division=0)
    prec = precision_score(test_labels, pred, zero_division=0)
    rec = recall_score(test_labels, pred, zero_division=0)
    fpr = float(np.mean(scores[test_labels == 0] > thr)) if (test_labels == 0).sum() > 0 else 0
    s = (f1 + pr + auc + prec + (1 - fpr)) / 5
    all_thr[f"P{pv}"] = {"f1": round(float(f1), 4), "precision": round(float(prec), 4),
                         "recall": round(float(rec), 4), "fpr": round(fpr, 4), "score": round(float(s), 4)}
    if pv == PRIMARY_PCT:
        primary = {"f1": round(float(f1), 4), "pr_auc": round(float(pr), 4), "auc": round(float(auc), 4),
                   "precision": round(float(prec), 4), "recall": round(float(rec), 4), "fpr": round(fpr, 4),
                   "score": round(float(s), 4), "threshold": f"P{PRIMARY_PCT}(fixed a-priori)"}

result = {
    "experiment": "B1: FD004 attribution run (clean protocol mirror + per-window dump)",
    "dataset": "fd004", "W": W, "EP": EP, "BS": BS, "n_sensors": N_S_a, "seed": args.seed,
    "protocol": {"split": split_mode, "test_excludes_train": True, "normalization": "train_only",
                 "threshold_rule": f"fixed P{PRIMARY_PCT} (a-priori)"},
    "primary": primary, "threshold_free": {"pr_auc": round(float(pr), 4), "auc": round(float(auc), 4)},
    "all_thresholds": all_thr, "time": round(time.time() - t0, 1),
    "npz": f"fd004_attr_v2_s{args.seed}.npz",
    "attribution_note": "FD004 txt无故障模式列（文献2模式未标注）——分解维度为工况×机组×逐发动机；工况由op settings聚类",
    "reference_archived_clean": "归档n=4: 0.6602±0.0609（本跑为独立样本，CUDA非确定性）"
}
with open(f"{OUT}/fd004_attr_v2_s{args.seed}.json", "w") as f:
    json.dump(result, f, indent=2)
log(f"PRIMARY(P{PRIMARY_PCT}): SCORE={primary['score']:.4f} AUC={auc:.4f} PR={pr:.4f}")
log(f"Saved: fd004_attr_v2_s{args.seed}.json")
log("DONE")
