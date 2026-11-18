# -*- coding: utf-8 -*-
"""fd00x_armed.py — FD00x 三臂对照（B/D 条件处理方案完整验证）
2026-11-13 补充实验：在 FD00x 上补全 A/B/D 对照矩阵。

臂定义（镜像 DS02 四臂逻辑，协议细节完全复用 clean_runner.py 冻结口径）：
  A = 全局归一化 + 无FiLM        （= clean_runner 配置，作交叉校验）
  B = 逐工况归一化 + 无FiLM      （工况处理方案：按六档离散工况逐通道 z-score）
  D = 全局归一化 + FiLM          （条件 = 工况三元组窗均值，模型侧条件化）

冻结协议（与 clean_runner 完全一致）：
  W=30 STR=30 EP=200 BS=16 N_S=7 LATENT=64 BETA=0.001 MAE
  engine_disjoint_65_35 / train-only 归一化 / P95 先验固定阈值 / 窗标签 majority
  训练窗上限 2500 / 验证窗上限 1000（同种子采样）

工况离散化（F1 普查冻结口径）：key = (round(s1,0), round(s2,2), round(s3,0))
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, argparse
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, required=True, choices=["fd001", "fd002", "fd003", "fd004"])
parser.add_argument("--arm", type=str, required=True, choices=["A", "B", "D", "Dshuf"])
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--W", type=int, default=30)
parser.add_argument("--EP", type=int, default=200)
parser.add_argument("--BS", type=int, default=16)
parser.add_argument("--n_sensors", type=int, default=7)
parser.add_argument("--primary_pct", type=int, default=95)
args = parser.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = args.W; STR = W; EP = args.EP; BS = args.BS
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
PRIMARY_PCT = args.primary_pct
COND_KEY_ROUND = (0, 2, 0)  # F1 普查冻结：round(s1,0), round(s2,2), round(s3,0)

# ============ 数据加载（含工况三元组）============
def load_fd(fd_num):
    fp = f"/root/autodl-tmp/data/C-MAPSS/train_FD00{fd_num}.txt"
    rows = []
    with open(fp) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 26:
                eng = int(parts[0])
                settings = [float(parts[2]), float(parts[3]), float(parts[4])]
                sens = [float(x) for x in parts[5:26]]
                rows.append((eng, settings, sens))
    groups = {}
    for eng, st, sens in rows:
        g = groups.setdefault(eng, {"st": [], "sx": []})
        g["st"].append(st); g["sx"].append(sens)
    out = {}
    for eng, g in groups.items():
        Xg = np.nan_to_num(np.array(g["sx"], dtype=np.float32))
        Sg = np.array(g["st"], dtype=np.float32)
        n = len(Xg)
        y = np.zeros(n, dtype=int); y[int(n * 0.7):] = 1
        out[eng] = (Xg, Sg, y)
    return out, f"C-MAPSS FD00{fd_num} (engines={len(out)})"

groups, ds_name = load_fd(int(args.dataset[-1]))
N_S = args.n_sensors
log(f"=== {ds_name} arm={args.arm} W={W} EP={EP} BS={BS} N_S={N_S} seed={args.seed} ===")

# ============ 按组构窗（不跨组边界），同时存窗内工况三元组均值与逐timestep工况 ============
def build_windows(Xg, Sg, yg):
    ws, ls, cs, ss = [], [], [], []
    for t in range(W - 1, len(Xg), STR):
        win = Xg[t - W + 1:t + 1]
        lab = 1 if yg[t - W + 1:t + 1].sum() > (W // 2) else 0
        ws.append(win.T); ls.append(lab); cs.append(Sg[t - W + 1:t + 1].mean(0))
        ss.append(Sg[t - W + 1:t + 1])   # (W,3) 逐timestep工况
    return ws, ls, cs, ss

all_group_windows = {}
for gname, (Xg, Sg, yg) in groups.items():
    ws, ls, cs, ss = build_windows(Xg, Sg, yg)
    if len(ws) > 0:
        all_group_windows[gname] = (ws, ls, cs, ss)

# ============ 发动机不相交划分 65/35（与 clean_runner 一致）============
gnames = list(all_group_windows.keys())
n_tr = int(len(gnames) * 0.65)
train_groups, test_groups = gnames[:n_tr], gnames[n_tr:]
split_mode = "engine_disjoint_65_35"

tr_items = []
for g in train_groups:
    ws, ls, cs, ss = all_group_windows[g]
    tr_items += [(w, l, c, s) for w, l, c, s in zip(ws, ls, cs, ss) if l == 0]
nv = int(len(tr_items) * 0.15)
tr_w = tr_items[:len(tr_items) - nv]; va_w = tr_items[len(tr_items) - nv:]
te_items = []
for g in test_groups:
    ws, ls, cs, ss = all_group_windows[g]
    te_items += list(zip(ws, ls, cs, ss))
te_w = te_items

if len(tr_w) > 2500:
    _rng = np.random.RandomState(args.seed)
    tr_w = [tr_w[i] for i in _rng.choice(len(tr_w), 2500, replace=False)]
if len(va_w) > 1000:
    _rng2 = np.random.RandomState(args.seed + 1)
    va_w = [va_w[i] for i in _rng2.choice(len(va_w), 1000, replace=False)]
log(f"Split: {split_mode} | train(norm)={len(tr_w)} val(norm)={len(va_w)} test={len(te_w)} "
    f"(test anomaly={sum(l for _, l, _, _ in te_w)})")
if len(tr_w) < 5 or len(va_w) < 2 or len(te_w) < 5 or sum(l for _, l, _, _ in te_w) < 2:
    log("ERROR: insufficient windows"); sys.exit(1)

# ============ 传感器选择（方差Top-N, 仅按训练数据）============
tr_arr = np.array([w for w, _, _, _ in tr_w])
var = tr_arr.var(axis=(0, 2))
keep = np.argsort(var)[-N_S:]
def sel(w): return w[keep]

# ============ 工况键映射（逐timestep口径，仅训练机组冻结）============
def cond_key(s3vec):
    return (round(float(s3vec[0]), COND_KEY_ROUND[0]),
            round(float(s3vec[1]), COND_KEY_ROUND[1]),
            round(float(s3vec[2]), COND_KEY_ROUND[2]))
train_keys = set()
for _, _, _, s_win in tr_w:
    for j in range(s_win.shape[0]):
        train_keys.add(cond_key(s_win[j]))
cond_list = sorted(train_keys)
cond_idx = {k: i for i, k in enumerate(cond_list)}
log(f"工况档数(逐timestep)={len(cond_list)} keys={cond_list}")
test_keys = set()
for _, _, _, s_win in te_w:
    for j in range(s_win.shape[0]):
        test_keys.add(cond_key(s_win[j]))
te_unseen_keys = sorted(test_keys - train_keys)
log(f"测试未见工况键数={len(te_unseen_keys)} {te_unseen_keys[:10]}")

# ============ 归一化（仅训练正常窗统计）============
tr_sel = np.array([sel(w) for w, _, _, _ in tr_w])
mx = tr_sel.mean(axis=(0, 2)); sx = tr_sel.std(axis=(0, 2)) + 1e-6

# B 臂：逐工况逐通道统计（训练正常窗 timestep 级，工况键=逐timestep六档）
if args.arm == "B":
    n_cond = len(cond_list)
    acc = {i: [np.zeros(N_S), np.zeros(N_S), 0] for i in range(n_cond)}
    for w, _, _, s_win in tr_w:
        wsel = sel(w)                      # (N_S, W)
        for j in range(wsel.shape[1]):
            k = cond_key(s_win[j])
            if k in cond_idx:
                a = acc[cond_idx[k]]
                a[0] += wsel[:, j]; a[1] += wsel[:, j] * wsel[:, j]; a[2] += 1
    MU = np.zeros((n_cond, N_S)); SD = np.ones((n_cond, N_S))
    for i in range(n_cond):
        if acc[i][2] > 0:
            mu = acc[i][0] / acc[i][2]
            MU[i] = mu; SD[i] = np.sqrt(np.maximum(acc[i][1]/acc[i][2] - mu*mu, 0.0)) + 1e-6
    gmu, gsd = mx, sx
    log(f"[B] 各工况timestep数={[acc[i][2] for i in range(n_cond)]}")
    def norm_win(w, s_win):
        wsel = sel(w)                      # (N_S, W)
        out = np.empty_like(wsel)
        for j in range(wsel.shape[1]):
            k = cond_key(s_win[j])
            i = cond_idx.get(k, -1)
            if i < 0 or acc[i][2] == 0:
                out[:, j] = (wsel[:, j] - gmu) / gsd
            else:
                out[:, j] = (wsel[:, j] - MU[i]) / SD[i]
        return out
else:
    def norm_win(w, s_win):
        return (sel(w) - mx[:, None]) / sx[:, None]

# D 臂条件向量：窗内工况三元组均值（连续），按训练正常窗统计归一化
tr_cond_arr = np.array([c for _, _, c, _ in tr_w])
mc = tr_cond_arr.mean(0); sc = tr_cond_arr.std(0) + 1e-6
COND_DIM = 3

train_t = [torch.tensor(norm_win(w, s), dtype=torch.float32) for w, _, _, s in tr_w]
val_t   = [torch.tensor(norm_win(w, s), dtype=torch.float32) for w, _, _, s in va_w]
test_t  = [torch.tensor(norm_win(w, s), dtype=torch.float32) for w, _, _, s in te_w]
train_c = [torch.tensor((c - mc) / sc, dtype=torch.float32) for _, _, c, _ in tr_w]
val_c   = [torch.tensor((c - mc) / sc, dtype=torch.float32) for _, _, c, _ in va_w]
test_c  = [torch.tensor((c - mc) / sc, dtype=torch.float32) for _, _, c, _ in te_w]
# D-shuf 对照：条件向量与样本的对应关系被随机置换（架构不变、条件无信息）
if args.arm == "Dshuf":
    _r = np.random.RandomState(9000 + args.seed)
    _p = _r.permutation(len(train_c)); train_c = [train_c[i] for i in _p]
    _q = _r.permutation(len(val_c));   val_c   = [val_c[i] for i in _q]
    _t = _r.permutation(len(test_c));  test_c  = [test_c[i] for i in _t]
    log("[D-shuf] cond permuted: train/val/test = %d/%d/%d" % (len(_p), len(_q), len(_t)))
test_labels = np.array([l for _, l, _, _ in te_w])
USE_FILM = (args.arm in ("D", "Dshuf"))

# ============ 模型（同 clean_runner + 可选 FiLM）============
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
    def __init__(self, ns, dm, w, lat, cond_dim, use_film):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm; self.use_film = use_film
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        p = h[:, :-2, :].mean(1).reshape(B, self.ns, self.dm); f = p.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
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
head = Head(N_S_a, D_M, W, LATENT, COND_DIM, USE_FILM).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                     {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idxp = perm[bi:bi + BS]; B = len(idxp)
        ctxs = torch.stack([train_t[i] for i in idxp]).cuda()
        conds = torch.stack([train_c[i] for i in idxp]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h, conds)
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

def score_set(ts, cs_list):
    out = []
    with torch.no_grad():
        for x, c in zip(ts, cs_list):
            h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
            cond = c.cuda().unsqueeze(0)
            xh, _, _ = head(h, cond)
            out.append(float(((x.cuda() - xh) ** 2).mean().item()))
    return np.nan_to_num(np.array(out))

vs = score_set(val_t, val_c)
scores = score_set(test_t, test_c)

pr = average_precision_score(test_labels, scores)
auc = roc_auc_score(test_labels, scores)

all_thr = {}
primary = None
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
    log(f"  P{pv}: F1={f1:.4f} P={prec:.4f} R={rec:.4f} FPR={fpr:.4f} SCORE={s:.4f}")

result = {
    "dataset": args.dataset, "arm": args.arm, "W": W, "EP": EP, "BS": BS, "n_sensors": N_S, "seed": args.seed,
    "cond_keys": [str(k) for k in cond_list], "n_cond": len(cond_list),
    "te_unseen_keys": [str(k) for k in te_unseen_keys],
    "protocol": {
        "split": split_mode, "test_excludes_train": True, "normalization": "train_only",
        "threshold_rule": f"fixed P{PRIMARY_PCT} (a-priori, no test selection)",
        "window_label": "majority", "cond_key_round": list(COND_KEY_ROUND),
        "arm": args.arm, "use_film": USE_FILM,
        "per_cond_norm": args.arm == "B",
    },
    "primary": primary, "threshold_free": {"pr_auc": round(float(pr), 4), "auc": round(float(auc), 4)},
    "all_thresholds": all_thr, "time": round(time.time() - t0, 1)
}
tag = f"fd00xarmed_{args.dataset}_{args.arm}_s{args.seed}"
with open(f"{OUT}/{tag}.json", "w") as f:
    json.dump(result, f, indent=2)
log(f"PRIMARY(P{PRIMARY_PCT} fixed) arm={args.arm}: F1={primary['f1']:.4f} SCORE={primary['score']:.4f} AUC={auc:.4f} PR={pr:.4f}")
log(f"Saved: {tag}.json")
log("DONE")

