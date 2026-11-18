# -*- coding: utf-8 -*-
"""GasPath E1(FiLM)/E2(no-FiLM) — 干净版"""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, sys, io, os, time, json, re, argparse
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

parser = argparse.ArgumentParser()
parser.add_argument("--arm", required=True, choices=["E1_film", "E2_nofcond"])
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
USE_FILM = (args.arm == "E1_film")

BASE = "/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = "/root/autodl-tmp/logs_results"
W = 3000; EP = 20; BS = 2
LATENT = 64; BETA = 0.001; WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0

def load_file(fp):
    lines = open(fp).read().strip().split('\n')
    return np.array([[float(x.strip()) for x in l.split(',')] for l in lines[:-1]])

def parse_name(fn):
    m = re.match(r'Test(\w+?)FaultRandTemp(\d)\.txt', fn)
    if m: return m.group(1), 'R' + m.group(2)
    m = re.match(r'Train(\w+?)Fault(-?\d+)\.txt', fn)
    if m: return m.group(1), int(m.group(2))
    return None, None

TRAIN = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTraining', 'Noise0')
TEST = os.path.join(BASE, 'EngineA', 'FlightTrajectoryForTesting', 'Noise0')

def build_windows(fp, label, temp):
    arr = load_file(fp)
    n = len(arr) // W
    return [(arr[j*W:(j+1)*W, 1:], label, temp) for j in range(n)]

log = lambda m: print(m, flush=True)

train_items, val_items, test_items = [], [], []
for fn in sorted(os.listdir(TRAIN)):
    state, temp = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    for w in build_windows(os.path.join(TRAIN, fn), label, temp):
        (val_items if temp == 15 else train_items).append(w)

for fn in sorted(os.listdir(TEST)):
    state, temp = parse_name(fn)
    if state is None: continue
    label = 0 if state == 'Non' else 1
    arr = load_file(os.path.join(TEST, fn))
    t0 = float(np.median(arr[:300, 5]))
    for w in build_windows(os.path.join(TEST, fn), label, t0):
        test_items.append(w)

log(f"Train={len(train_items)} Val={len(val_items)} Test={len(test_items)}")

X_tr = np.array([w for w, _, _ in train_items])
var_ch = X_tr.var(axis=(0, 2))
good = np.where(var_ch > 1e-8)[0]
N_S = len(good)
X_g = X_tr[:, good, :]
mx = X_g.mean(axis=(0, 2)); sx = X_g.std(axis=(0, 2)) + 1e-6

train_temps = [t for _, _, t in train_items if isinstance(t, (int, float))]
tm = np.mean(train_temps); ts = np.std(train_temps) + 1e-6

def get_cond(t):
    if isinstance(t, str): return torch.tensor([0.0])
    return torch.tensor([(t - tm) / ts], dtype=torch.float32)

train_t = [torch.tensor((w[good] - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _, _ in train_items]
val_t = [torch.tensor((w[good] - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _, _ in val_items]
test_t = [torch.tensor((w[good] - mx[:, None]) / sx[:, None], dtype=torch.float32) for w, _, _ in test_items]
train_cond = [get_cond(t) for _, _, t in train_items]
val_cond = [get_cond(t) for _, _, t in val_items]
test_cond = [get_cond(t) for _, _, t in test_items]
test_labels = np.array([l for _, l, _ in test_items])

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
    def __init__(self, ns, dm, w, lat, use_film):
        super().__init__()
        e = ns * dm
        self.to_mu = nn.Linear(e, lat); self.to_lv = nn.Linear(e, lat)
        if use_film: self.film = nn.Linear(1, lat * 2)
        self.use_film = use_film
        self.fl = nn.Linear(lat, e); self.re = nn.Linear(dm, w)
        self.ns = ns; self.dm = dm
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
N_S_a, L_tok, D_M = h0.shape
log(f"N_S={N_S_a} L_tok={L_tok} D_M={D_M}")
head = Head(N_S_a, D_M, W, LATENT, USE_FILM).cuda()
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
    if (ep + 1) % 5 == 0:
        log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()

def score_window(x, cond):
    with torch.no_grad():
        h = pipe.model.encode(context=x.cuda(), group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _ = head(h, cond.unsqueeze(0).cuda())
        return float(((x.cuda() - xh) ** 2).mean().item())

vs = np.array([score_window(val_t[i], val_cond[i]) for i in range(len(val_t))])
test_scores = np.array([score_window(test_t[i], test_cond[i]) for i in range(len(test_t))])

val_neg = [v for v, (_, l, _) in zip(vs, val_items) if l == 0]
theta = np.percentile(val_neg, 99)
pred = (test_scores > theta).astype(int)
f1 = f1_score(test_labels, pred, zero_division=0)
prec = precision_score(test_labels, pred, zero_division=0)
fpr = float(np.mean(test_scores[test_labels == 0] > theta))
auc = roc_auc_score(test_labels, test_scores)
pr = average_precision_score(test_labels, test_scores)
unified = (f1 + pr + auc + prec + (1 - fpr)) / 5

file_scores = {}
for i, (w, l, t) in enumerate(test_items):
    key = f"{round(t,0)}_{l}"
    if key not in file_scores:
        file_scores[key] = {'s': [], 'l': l}
    file_scores[key]['s'].append(test_scores[i])
fs = [np.mean(v['s']) for v in file_scores.values()]
fl = [v['l'] for v in file_scores.values()]
flight_auc = roc_auc_score(fl, fs) if len(set(fl)) > 1 else auc

result = {
    'experiment': f'GasPath {args.arm} seed={args.seed}',
    'arm': args.arm, 'seed': args.seed,
    'window_level': {'auc': round(float(auc), 4), 'pr_auc': round(float(pr), 4),
                      'f1': round(float(f1), 4), 'precision': round(float(prec), 4),
                      'fpr': round(fpr, 4), 'unified': round(float(unified), 4)},
    'flight_level': {'auc': round(float(flight_auc), 4)},
    'n_train': len(train_items), 'n_test': len(test_items),
    'time': round(time.time() - t0, 1),
}
tag = f"aero_f0b_{args.arm}_s{args.seed}"
json.dump(result, open(f"{OUT}/{tag}.json", "w"), indent=2)
log(f"AUC={auc:.4f} unified={unified:.4f} flight={flight_auc:.4f}")
log(f"Saved: {tag}.json")
log("DONE")
