# -*- coding: utf-8 -*-
"""delay_fpr_curve.py — A5③: FPR校准阈值下的检测延迟权衡曲线（FD001）

训练与delay_multithr.py完全一致（FD001, W60, EP50, BS32, random split 60/20/20, seed 42）；
差异：①dump全部测试窗口分数/标签/机组/周期 ②除P80-99外，按val正常分数的FPR目标(1/2/5/10/20%)校准阈值
③输出realized test FPR + 各档告警覆盖与提前量 → FPR-提前量权衡曲线数据
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)
OUT = "/root/autodl-tmp/logs_results"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 60; STR = 60; EP = 50; BS = 32; LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
SEED = 42

data = []
with open('/root/autodl-tmp/data/C-MAPSS/train_FD001.txt') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 26:
            data.append([int(parts[0]), int(parts[1])] + [float(x) for x in parts[5:26]])
df = pd.DataFrame(data, columns=['eng', 'cycle'] + ['s%d' % i for i in range(21)])
sensor_cols = ['s%d' % i for i in range(21)]
N_S = 14
X_all = df[sensor_cols].values.astype(np.float32)
var = np.var(X_all, axis=0)
top_idx = np.argsort(var)[-N_S:]
top_sensors = [sensor_cols[i] for i in sorted(top_idx)]

all_windows = []; all_labels = []; all_engs = []; all_cycles = []
for eng in sorted(df['eng'].unique()):
    ud = df[df['eng'] == eng].reset_index(drop=True)
    X = ud[top_sensors].values.astype(np.float32)
    n = len(X)
    y = np.zeros(n); y[int(n * 0.7):] = 1
    for t in range(W - 1, n, STR):
        all_windows.append(X[t - W + 1:t + 1].T)
        all_labels.append(1 if y[t - W + 1:t + 1].sum() > W // 2 else 0)
        all_engs.append(eng)
        all_cycles.append(t - W + 1)

all_windows = np.array(all_windows); all_labels = np.array(all_labels)
mx = all_windows[all_labels == 0].mean(axis=(0, 2)); sx = all_windows[all_labels == 0].std(axis=(0, 2)) + 1e-8
norm_windows = (all_windows - mx[:, None]) / sx[:, None]
np.random.seed(SEED)
idx = np.random.permutation(len(norm_windows))
n_train = int(len(idx) * 0.6); n_val = int(len(idx) * 0.2)
train_idx = [i for i in idx[:n_train] if all_labels[i] == 0]
val_idx = [i for i in idx[n_train:n_train + n_val] if all_labels[i] == 0]
test_idx = list(idx[n_train + n_val:])
train_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in train_idx]
val_t = [torch.tensor(norm_windows[i], dtype=torch.float32) for i in val_idx]
log("Train:%d Val:%d Test:%d" % (len(train_t), len(val_t), len(test_idx)))

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm
class IdentityNorm(nn.Module):
    def forward(self, x, ls=None):
        s = x.shape; return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype), torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, ls): return x
class Head(nn.Module):
    def __init__(self, ns, dm, w, lat):
        super().__init__(); e = ns * dm; self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w); self.ns = ns; self.dm = dm
    def forward(self, h):
        B = h.shape[0] // self.ns; p = h[:, :-2, :].mean(1).reshape(B, self.ns, self.dm); f = p.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f); z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        return self.re(self.fl(z).reshape(B, self.ns, self.dm)), mu, lv
log("Loading Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()
ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with torch.enable_grad(): h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
head = Head(N_S_a, D_M, W, LATENT).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC}, {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_t)); pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx_p = perm[bi:bi + BS]; B = len(idx_p)
        ctxs = torch.stack([train_t[i] for i in idx_p]).cuda(); context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, mu, lv = head(h); r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum((1, 2)).mean()
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean(); loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep + 1) % 25 == 0: log("Ep %d: %.4f (%ds)" % (ep + 1, loss.item(), time.time() - t0))
pipe.model.eval(); head.eval()

# ===== val分数（阈值标定） =====
vs = []
with torch.no_grad():
    for i in range(len(val_t)):
        x = val_t[i].cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h); vs.append(float(((x - xh) ** 2).mean().item()))
vs = np.nan_to_num(np.array(vs))

# ===== 全部测试窗口分数（A5③核心：dump） =====
test_scores_arr = []; test_labels_arr = []; test_engs_arr = []; test_cycles_arr = []
with torch.no_grad():
    for i in test_idx:
        x = torch.tensor(norm_windows[i], dtype=torch.float32).cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h)
        test_scores_arr.append(float(((x - xh) ** 2).mean().item()))
        test_labels_arr.append(int(all_labels[i])); test_engs_arr.append(int(all_engs[i])); test_cycles_arr.append(int(all_cycles[i]))
test_scores_arr = np.nan_to_num(np.array(test_scores_arr))
test_labels_arr = np.array(test_labels_arr); test_engs_arr = np.array(test_engs_arr); test_cycles_arr = np.array(test_cycles_arr)

np.savez(f"{OUT}/delay_fpr_scores_s{SEED}.npz",
         val_scores=vs, scores=test_scores_arr, labels=test_labels_arr,
         engines=test_engs_arr, cycles=test_cycles_arr)
log(f"Dumped delay_fpr_scores_s{SEED}.npz: {len(test_scores_arr)} test windows, {len(set(test_engs_arr))} engines")

# ===== 阈值体系：P百分位 + FPR目标校准 =====
engines = sorted(set(test_engs_arr))
def engine_n(eng):
    return int((df['eng'] == eng).sum())

def delays_at_threshold(thr, k=1):
    """返回 per-engine delay dict 与 realized FPR"""
    normal_mask = test_labels_arr == 0
    fpr_realized = float(np.mean(test_scores_arr[normal_mask] > thr)) if normal_mask.any() else 0.0
    out = {}
    for eng in engines:
        m = test_engs_arr == eng
        order = np.argsort(test_cycles_arr[m])
        cycs = test_cycles_arr[m][order]; scs = test_scores_arr[m][order]
        n = engine_n(eng); dep_start = int(n * 0.7)
        cnt = 0; first = None
        for cyc, s in zip(cycs, scs):
            if s > thr:
                cnt += 1
                if cnt >= k: first = cyc; break
            else: cnt = 0
        out[eng] = (dep_start - first) if first is not None else None
    return fpr_realized, out

curve = {}
for pv in [80, 90, 95, 99]:
    thr = float(np.percentile(vs, pv))
    fpr_r, delays = delays_at_threshold(thr, k=1)
    alarmed = [d for d in delays.values() if d is not None]
    pos = [d for d in alarmed if d > 0]; neg = [d for d in alarmed if d <= 0]
    curve[f"P{pv}"] = {
        "thr": thr, "realized_test_fpr": round(fpr_r, 4),
        "alarmed": len(alarmed), "total": len(engines),
        "pos_count": len(pos), "pos_mean_advance": round(float(np.mean(pos)), 1) if pos else None,
        "neg_count": len(neg), "neg_mean_lag": round(float(np.mean(neg)), 1) if neg else None
    }
for fpr_t in [0.01, 0.02, 0.05, 0.10, 0.20]:
    thr = float(np.quantile(vs, 1 - fpr_t))
    fpr_r, delays = delays_at_threshold(thr, k=1)
    alarmed = [d for d in delays.values() if d is not None]
    pos = [d for d in alarmed if d > 0]; neg = [d for d in alarmed if d <= 0]
    curve[f"FPR@{fpr_t:.0%}"] = {
        "thr": thr, "target_fpr": fpr_t, "realized_test_fpr": round(fpr_r, 4),
        "alarmed": len(alarmed), "total": len(engines),
        "pos_count": len(pos), "pos_mean_advance": round(float(np.mean(pos)), 1) if pos else None,
        "pos_range": [int(min(pos)), int(max(pos))] if pos else None,
        "neg_count": len(neg), "neg_mean_lag": round(float(np.mean(neg)), 1) if neg else None
    }
    log(f"FPR@{fpr_t:.0%}: realized={fpr_r:.3f}, 告警{len(alarmed)}/{len(engines)}, 提前{len(pos)}台均值{curve[f'FPR@{fpr_t:.0%}']['pos_mean_advance']}")

result = {
    "experiment": "A5-3: FPR-calibrated detection delay tradeoff curve (FD001, 46 engines)",
    "protocol": "同delay_multithr.py（W60/EP50/BS32/random split 60/20/20/seed42）；阈值=验证正常分数目标FPR分位（先验）；realized FPR按测试正常窗口实测",
    "seed": SEED, "n_test_engines": len(engines),
    "curve": curve,
    "npz": f"delay_fpr_scores_s{SEED}.npz",
    "note": "k=1；delay=退化起点(70%寿命)-首告警周期，正值=提前；与detection_delay_fixed_stats.json（P80-99口径）同协议可对照"
}
with open(f"{OUT}/delay_fpr_curve.json", "w") as f:
    json.dump(result, f, indent=2)
log("Saved: delay_fpr_curve.json")
log("DONE")
