# -*- coding: utf-8 -*-
"""
GasPath E1(FiLM)/E2(no-FiLM) v4 — 冻结编码器 + 特征缓存 + 温度标定

v3全量微调在W=3000下OOM（实测：BS=2时单窗编码带梯度即占满23.5GB，激活存储≈14×3000×D_M×层数）。
v4方案：
  1) 编码器冻结(eval模式, 不参与优化), pooled特征一次缓存(确定性, 两臂/各种子共用)
  2) 仅训练重构头(VAE+FiLM), E1/E2同预算——内部比较有效
  3) 温度标定: col5为开尔文进气总温, 用train文件(文件名摄氏)线性回归自校准→测试温度转摄氏
     (v3缺陷: 测试t0直接用开尔文值与摄氏tm/ts归一化, 条件被推到z≈+14, FiLM被人为劣化)
  4) 评估期VAE取mu(确定性), v3为随机采样
E3(冻结零适应AUC 0.958)为参照上界。协议偏离已在JSON中记录。
"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, sys, io, os, time, json, re, argparse
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

parser = argparse.ArgumentParser()
parser.add_argument("--arm", default="cache", choices=["cache", "E1_film", "E2_nofcond"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
USE_FILM = (args.arm == "E1_film")

BASE = "/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
FEAT = "/root/autodl-tmp/aero_features.pt"
W = 3000; EP = 60; BS = 64
LATENT = 64; BETA = 0.001; WD = 0.001; LR_HEAD = 5e-3; GRAD_CLIP = 1.0
CACHE_BS = 8

log = lambda m: print(m, flush=True)

def load_file(fp):
    lines = open(fp).read().strip().split('\n')
    return np.array([[float(x.strip()) for x in l.split(',')] for l in lines[:-1]])

def parse_name(fn):
    m = re.match(r'Test(\w+?)FaultRandTemp(\d)\.txt', fn)
    if m: return m.group(1), 'RandTemp' + m.group(2)
    m = re.match(r'Train(\w+?)Fault(-?\d+)\.txt', fn)
    if m: return m.group(1), int(m.group(2))
    return None, None

TRAIN = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTraining', 'Noise0')
TEST = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTesting', 'Noise0')

def build_windows(fp, label, temp):
    arr = load_file(fp)
    n = len(arr) // W
    # 窗口存为 (n_ch, W)——与F2c/main管线一致: 每通道一条序列, encode按组编码
    # (v3/v4此前存(W, n_ch)导致: ①var算成逐时间点 ②通道选择落在时间轴 ③encode把W行当W条序列→组注意力3000×3000→OOM)
    return [(arr[j*W:(j+1)*W, 1:].T, label, temp) for j in range(n)]

# ==== 数据加载 ====
t_start = time.time()
train_items, val_items, test_items = [], [], []
for fn in sorted(os.listdir(TRAIN)):
    state, temp = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    for w in build_windows(os.path.join(TRAIN, fn), label, temp):
        (val_items if temp == 15 else train_items).append(w)

test_raw_t = {}
for fn in sorted(os.listdir(TEST)):
    state, rt = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    arr = load_file(os.path.join(TEST, fn))
    t0 = float(np.median(arr[:300, 5]))  # col5=进气总温(开尔文), 地面段中位数
    test_raw_t[fn] = t0
    n = len(arr) // W
    for j in range(n):
        test_items.append((arr[j*W:(j+1)*W, 1:].T, label, t0, fn))

log(f"Train={len(train_items)} Val={len(val_items)} Test={len(test_items)} (加载{time.time()-t_start:.0f}s)")

X_tr = np.array([w for w, _, _ in train_items])
var_ch = X_tr.var(axis=(0, 2))
good = np.where(var_ch > 1e-8)[0]
N_S = len(good)
mx = X_tr[:, good, :].mean(axis=(0, 2)); sx = X_tr[:, good, :].std(axis=(0, 2)) + 1e-6

# ==== 温度标定: col5(开尔文) → 文件名摄氏, 用训练文件自校准 ====
cal_pairs = []
for fn in sorted(os.listdir(TRAIN)):
    state, temp = parse_name(fn)
    if state is None or not isinstance(temp, int): continue
    arr = load_file(os.path.join(TRAIN, fn))
    cal_pairs.append((float(np.median(arr[:300, 5])), temp))
cal_x = np.array([p[0] for p in cal_pairs]); cal_y = np.array([p[1] for p in cal_pairs])
A = np.vstack([cal_x, np.ones_like(cal_x)]).T
coef, *_ = np.linalg.lstsq(A, cal_y, rcond=None)
pred = A @ coef
r2 = 1 - ((cal_y - pred)**2).sum() / ((cal_y - cal_y.mean())**2).sum()
log(f"温度标定: 摄氏 = {coef[0]:.4f}×col5 {coef[1]:+.2f}, R2={r2:.4f} (n={len(cal_pairs)}文件)")
assert r2 > 0.95, "col5与文件名温度线性关系不成立, 中止待人工核查"
to_celsius = lambda t0: coef[0] * t0 + coef[1]

train_temps_c = [float(t) for _, _, t in train_items]
tm = float(np.mean(train_temps_c)); ts = float(np.std(train_temps_c)) + 1e-6
test_temps_c = sorted(set(round(to_celsius(t), 1) for _, _, t, _ in test_items))
log(f"训练温度(摄氏): mean={tm:.1f} std={ts:.1f}; 测试估计(摄氏): {test_temps_c}")

def norm_tensor(w):
    return torch.tensor((w[good] - mx[:, None]) / sx[:, None], dtype=torch.float32)

# 逐文件首温度(同一文件所有窗共享)
test_temps_est_first = {}
for w, l, t, fn in test_items:
    if fn not in test_temps_est_first:
        test_temps_est_first[fn] = to_celsius(t)

train_t = [norm_tensor(w) for w, _, _ in train_items]
val_t = [norm_tensor(w) for w, _, _ in val_items]
test_t = [norm_tensor(w) for w, _, _, _ in test_items]

get_cond = lambda tc: torch.tensor([(tc - tm) / ts], dtype=torch.float32)
train_cond = [get_cond(t) for _, _, t in train_items]
val_cond = [get_cond(t) for _, _, t in val_items]
test_cond = [get_cond(to_celsius(t)) for _, _, t, _ in test_items]
val_labels = np.array([l for _, l, _ in val_items])
test_labels = np.array([l for _, l, _, _ in test_items])
test_files = [fn for _, _, _, fn in test_items]

# 条件外推度量
test_z = np.array([(to_celsius(t) - tm) / ts for _, _, t, _ in test_items])
delta_support = float(np.max(np.abs(test_z)))

# ==== cache模式: 冻结编码器, 一次编码所有窗 ====
if args.arm == "cache":
    torch.manual_seed(42)
    from chronos import Chronos2Pipeline
    from chronos.chronos_bolt import InstanceNorm

    class IN(nn.Module):
        def forward(self, x, ls=None):
            s = x.shape
            return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                       torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
        def inverse(self, x, ls): return x

    log("Loading Chronos-2...")
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IN())
    pipe.model.eval()

    ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
    with torch.no_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    NS_a, L_tok, D_M = h0.shape
    del h0
    torch.cuda.empty_cache()
    log(f"N_S={NS_a} L_tok={L_tok} D_M={D_M}")
    assert NS_a == N_S, f"编码通道数{NS_a}!=选定{N_S}"

    def encode_batch(ws):
        B = len(ws)
        ctx = torch.stack(ws).reshape(B * N_S, W).cuda()
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
        with torch.no_grad():
            h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
        return h[:, :-2, :].mean(1).reshape(B, N_S, D_M).float().cpu()

    def cache_all(ts_list, name):
        outs = []
        t0 = time.time()
        for i in range(0, len(ts_list), CACHE_BS):
            outs.append(encode_batch(ts_list[i:i + CACHE_BS]))
            if (i // CACHE_BS) % 20 == 0:
                log(f"  {name}编码: {i}/{len(ts_list)} ({time.time()-t0:.0f}s)")
        return torch.cat(outs)

    feats_train = cache_all(train_t, 'train')
    feats_val = cache_all(val_t, 'val')
    feats_test = cache_all(test_t, 'test')
    torch.save({
        'feats_train': feats_train, 'feats_val': feats_val, 'feats_test': feats_test,
        'X_train': torch.stack(train_t), 'X_val': torch.stack(val_t), 'X_test': torch.stack(test_t),
        'cond_train': torch.cat(train_cond), 'cond_val': torch.cat(val_cond), 'cond_test': torch.cat(test_cond),
        'val_labels': torch.tensor(val_labels), 'test_labels': torch.tensor(test_labels),
        'test_files': test_files,
        'meta': {'N_S': N_S, 'L_tok': int(L_tok), 'D_M': int(D_M), 'W': W, 'good': good.tolist(),
                 'temp_cal': {'slope': float(coef[0]), 'intercept': float(coef[1]), 'r2': float(r2)},
                 'tm': tm, 'ts': ts, 'test_temps_c': test_temps_c,
                 'delta_support_z': delta_support},
    }, FEAT)
    log(f"特征已缓存: {FEAT} (总耗时{time.time()-t_start:.0f}s)")
    log("DONE")
    sys.exit(0)

# ==== E1/E2模式: 载入缓存, 仅训练头 ====
d = torch.load(FEAT, weights_only=False)
N_S = d['meta']['N_S']; D_M = d['meta']['D_M']
torch.manual_seed(args.seed); np.random.seed(args.seed)

class Head(nn.Module):
    def __init__(self, ns, dm, w, lat, use_film):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        if use_film: self.film = nn.Linear(1, lat * 2)
        self.use_film = use_film
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
    def forward(self, pooled, cond, sample=True):
        B = pooled.shape[0]
        f = pooled.reshape(B, -1)
        mu = self.to_mu(f); lv = self.to_lv(f)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv) if sample else mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        return self.re(self.fl(z).reshape(B, self.ns, self.dm)), mu, lv

head = Head(N_S, D_M, W, LATENT, USE_FILM).cuda()
opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

F_tr = d['feats_train'].cuda(); X_trT = d['X_train'].cuda()
F_va = d['feats_val'].cuda(); X_va = d['X_val'].cuda()
F_te = d['feats_test'].cuda(); X_te = d['X_test'].cuda()
# 条件张量: torch.cat缓存为1维(n,), FiLM需(n,1)——view修复(v4曾致E1全种子崩溃)
C_tr = d['cond_train'].view(-1, 1).float().cuda()
C_va = d['cond_val'].view(-1, 1).float().cuda()
C_te = d['cond_test'].view(-1, 1).float().cuda()
val_labels = d['val_labels'].numpy(); test_labels = d['test_labels'].numpy()
N = F_tr.shape[0]

t0 = time.time()
for ep in range(EP):
    head.train()
    perm = np.random.permutation(N)
    for bi in range(0, N, BS):
        idx = torch.tensor(perm[bi:bi + BS])
        xh, mu, lv = head(F_tr[idx], C_tr[idx], sample=True)
        r = F.l1_loss(xh, X_trT[idx], reduction='none').sum((1, 2)).mean()
        kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1).mean()
        loss = r + BETA * kl
        if torch.isnan(loss) or torch.isinf(loss):
            opt.zero_grad(); continue
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), GRAD_CLIP); opt.step()
    sch.step()
    if (ep + 1) % 20 == 0:
        log(f"Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

head.eval()
def score(feats, X, cond):
    with torch.no_grad():
        xh, _, _ = head(feats, cond, sample=False)  # 评估期取mu, 确定性
        return ((X - xh) ** 2).mean(dim=(1, 2)).cpu().numpy()

vs = score(F_va, X_va, C_va)
test_scores = score(F_te, X_te, C_te)

val_neg = vs[val_labels == 0]
theta = float(np.percentile(val_neg, 99))
pred = (test_scores > theta).astype(int)
f1 = f1_score(test_labels, pred, zero_division=0)
prec = precision_score(test_labels, pred, zero_division=0)
fpr = float(np.mean(test_scores[test_labels == 0] > theta))
auc = roc_auc_score(test_labels, test_scores)
pr = average_precision_score(test_labels, test_scores)
unified = (f1 + pr + auc + prec + (1 - fpr)) / 5

# 文件级
per_file = {}
for i, fn in enumerate(d['test_files']):
    per_file.setdefault(fn, {'s': [], 'l': int(test_labels[i])})['s'].append(float(test_scores[i]))
fs = [np.mean(v['s']) for v in per_file.values()]
fl = [v['l'] for v in per_file.values()]
flight_auc = roc_auc_score(fl, fs) if len(set(fl)) > 1 else auc

# 逐文件记录(温度对照用): file, label, 估计摄氏温度, 窗均分
per_file_list = [{'file': fn, 'label': v['l'],
                  'temp_c': round(float(test_temps_est_first.get(fn, float('nan'))), 1),
                  'mean_score': round(float(np.mean(v['s'])), 4),
                  'n_windows': len(v['s'])}
                 for fn, v in per_file.items()]

# 按温度分组AUC(外推对照): 由缓存的条件z反推摄氏温度
test_temps_est = np.array([d['cond_test'][i].item() * d['meta']['ts'] + d['meta']['tm']
                           for i in range(len(test_scores))])
temp_auc = {}
for tc in d['meta']['test_temps_c']:
    z = (tc - d['meta']['tm']) / d['meta']['ts']
    mask = np.isclose(test_temps_est, tc, atol=0.6)
    ys = test_labels[mask]; ss = test_scores[mask]
    if len(set(ys.tolist())) > 1 and mask.sum() >= 10:
        temp_auc[str(tc)] = {'z': round(float(z), 2), 'n': int(mask.sum()),
                             'auc': round(float(roc_auc_score(ys, ss)), 4)}

result = {
    'experiment': f'GasPath {args.arm} seed={args.seed} (v4 frozen-encoder)',
    'arm': args.arm, 'seed': args.seed,
    'protocol_note': ('v4: 编码器冻结+特征缓存(v3全量微调W=3000在24GB OOM, 实测BS=2单窗带梯度编码23.5GB); '
                      '仅训练重构头(VAE+FiLM), EP=60, BS=64, 评估取mu; '
                      '温度标定 col5开尔文→摄氏(线性回归自校准R2=%.3f)' % d['meta']['temp_cal']['r2']),
    'window_level': {'auc': round(float(auc), 4), 'pr_auc': round(float(pr), 4),
                     'f1': round(float(f1), 4), 'precision': round(float(prec), 4),
                     'fpr': round(fpr, 4), 'unified': round(float(unified), 4)},
    'flight_level': {'auc': round(float(flight_auc), 4)},
    'condition_extrapolation': {
        'train_temps_c': sorted(set(round(t, 1) for t in train_temps_c)),
        'test_temps_c': d['meta']['test_temps_c'],
        'delta_support_z': d['meta']['delta_support_z'],
        'per_temp_auc': temp_auc,
    },
    'n_train': len(train_items), 'n_val': len(val_items), 'n_test': len(test_items),
    'per_file': per_file_list,
    'time': round(time.time() - t0, 1),
}
tag = f"aero_f0b_{args.arm}_s{args.seed}"
json.dump(result, open(f"{OUT}/{tag}.json", "w"), indent=2, ensure_ascii=False)
log(f"AUC={auc:.4f} unified={unified:.4f} flight={flight_auc:.4f}")
log(f"Saved: {tag}.json")
log("DONE")
