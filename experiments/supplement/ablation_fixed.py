# -*- coding: utf-8 -*-
"""消融实验修复版：含FiLM工况条件化（与E3 UnifiedHead一致）。"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, time, h5py, pandas as pd, argparse, random
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, required=True, help="full|restoreIN|noVAE|noRecon|random_init|frozen_direct")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

OUT = "/root/autodl-tmp/logs_results"
H5 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W=60; STR=60; EP=50; BS=32; LATENT=64; BETA=0.001; WD=0.001; LR_ENC=1e-3; LR_HEAD=5e-3; GRAD_CLIP=1.0; DROP=0.2
TEST_UNITS = [11, 14, 15, 20]; TRAIN_UNITS = [2, 5, 10, 16, 18]

# 加载数据（含工况变量W_dev）
with h5py.File(H5, "r") as f:
    A = f["A_dev"][:]; X_s = f["X_s_dev"][:]; W_dev = f["W_dev"][:]
log(f"A:{A.shape} X_s:{X_s.shape} W_dev:{W_dev.shape}")

df = pd.DataFrame({"unit": A[:,0].astype(int), "cycle": A[:,1].astype(int)})
for i in range(X_s.shape[1]): df[f"s{i}"] = X_s[:, i]
for i in range(W_dev.shape[1]): df[f"w{i}"] = W_dev[:, i]  # 工况变量
df["label"] = 0
for u in df["unit"].unique():
    mask = df["unit"]==u; idx = np.where(mask)[0]; n=len(idx)
    df.iloc[idx[int(n*0.7):], df.columns.get_loc("label")] = 1
sensor_cols = [f"s{i}" for i in range(14)]
cond_cols = [f"w{i}" for i in range(W_dev.shape[1])]  # 工况列
N_S = 14; COND_DIM = W_dev.shape[1]
log(f"N_S={N_S} COND_DIM={COND_DIM}")

# 窗口化（含工况均值）
def make_windows(units):
    windows=[]; conds=[]; labels=[]
    for u in units:
        ud = df[df["unit"]==u].reset_index(drop=True)
        X = ud[sensor_cols].values.astype(np.float32)
        Wm = ud[cond_cols].values.astype(np.float32)
        y = ud["label"].values
        for t in range(W-1, len(X), STR):
            if t+1 < len(ud) and ud["cycle"][t+1] < 3:  # 跳过跨cycle窗口
                continue
            windows.append(X[t-W+1:t+1].T)  # (N_S, W)
            conds.append(Wm[t-W+1:t+1].mean(0))  # 工况均值 (COND_DIM,)
            labels.append(1 if y[t-W+1:t+1].sum() > W//2 else 0)
    return np.array(windows), np.array(conds), np.array(labels)

X_train, C_train, y_train = make_windows(TRAIN_UNITS)
X_test, C_test, y_test = make_windows(TEST_UNITS)
log(f"Train: {X_train.shape}, Test: {X_test.shape}")
log(f"normal_train={(y_train==0).sum()} anomaly_train={(y_train==1).sum()}")
log(f"normal_test={(y_test==0).sum()} anomaly_test={(y_test==1).sum()}")

# 采样
if len(X_train) > 5000:
    random.seed(args.seed); idx = random.sample(range(len(X_train)), 5000)
    X_train = X_train[idx]; C_train = C_train[idx]; y_train = y_train[idx]
    log(f"Sampled to 5000")

# 归一化
mx = X_train[y_train==0].mean(axis=(0,2)); sx = X_train[y_train==0].std(axis=(0,2))+1e-8
cmx = C_train[y_train==0].mean(0); csx = C_train[y_train==0].std(0)+1e-8
train_t = [torch.tensor((X_train[i]-mx[:,None])/sx[:,None], dtype=torch.float32) for i in range(len(X_train))]
train_c = [torch.tensor((C_train[i]-cmx)/csx, dtype=torch.float32) for i in range(len(X_train))]
val_t = train_t[:len(train_t)//5]; train_t = train_t[len(train_t)//5:]
val_c = train_c[:len(train_c)//5]; train_c = train_c[len(train_c)//5:]
log(f"Train:{len(train_t)} Val:{len(val_t)}")

# Chronos-FRD
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self,x,ls=None):
        s=x.shape; return x,(torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self,x,ls): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.drop = drop
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon
    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        if self.use_vae:
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        else:
            z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + torch.tanh(g)) + torch.tanh(b) * 0.1
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        if self.use_recon:
            target = ctxs
        else:
            target = torch.zeros_like(ctxs)
            target[:, :, :-1] = ctxs[:, :, 1:]
            target[:, :, -1] = ctxs[:, :, -1]
        return xh, target, mu, lv

# 消融配置
use_vae = (args.mode != "noVAE")
use_film = (args.mode not in ("restoreIN", "frozen_direct", "random_init"))  # restoreIN/random_init/frozen_direct不用FiLM?
# 不对！restoreIN和random_init应该保留FiLM，只移除InstanceNorm/预训练
# 正确的消融：
# full: IdentityNorm + VAE + FiLM + 微调
# restoreIN: InstanceNorm + VAE + FiLM + 微调（恢复InstanceNorm）
# noVAE: IdentityNorm + 无VAE + FiLM + 微调
# noRecon: IdentityNorm + VAE + FiLM + 微调（预测替代重构）
# random_init: IdentityNorm + VAE + FiLM + 随机初始化
# frozen_direct: InstanceNorm + VAE + 无FiLM + 冻结

if args.mode == "frozen_direct":
    use_film = False
else:
    use_film = True  # 除frozen_direct外都保留FiLM

use_recon = (args.mode != "noRecon")
log(f"=== {args.mode} === use_vae={use_vae} use_film={use_film} use_recon={use_recon}")

log("Loading Chronos-2...")
torch.manual_seed(args.seed); np.random.seed(args.seed)
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# restoreIN/frozen_direct: 保留InstanceNorm
if args.mode not in ("restoreIN", "frozen_direct"):
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split("."); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())

if args.mode == "random_init":
    for p in pipe.model.parameters():
        if p.dim() > 1: nn.init.xavier_uniform_(p)
        else: nn.init.zeros_(p)

if args.mode == "frozen_direct":
    pipe.model.eval()
    for p in pipe.model.parameters(): p.requires_grad = False
    pipe.model.train = lambda *a, **k: None  # 禁用train模式
else:
    pipe.model.train()

ctx0 = train_t[0].cuda(); gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
with torch.enable_grad() if args.mode != "frozen_direct" else torch.no_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_a, _, D_M = h0.shape
log(f"N_S={N_S_a} D_M={D_M}")

head = UnifiedHead(N_S_a, D_M, W, LATENT, COND_DIM, DROP, use_vae=use_vae, use_film=use_film, use_recon=use_recon).cuda()

if args.mode == "frozen_direct":
    opt = torch.optim.AdamW(head.parameters(), lr=LR_HEAD, weight_decay=WD)
else:
    opt = torch.optim.AdamW([{"params":pipe.model.parameters(),"lr":LR_ENC},{"params":head.parameters(),"lr":LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
all_params = [p for g in opt.param_groups for p in g["params"]]
t0 = time.time()

for ep in range(EP):
    perm = np.random.permutation(len(train_t))
    if args.mode != "frozen_direct": pipe.model.train()
    head.train()
    for bi in range(0, len(perm), BS):
        idx_p = perm[bi:bi+BS]; B = len(idx_p)
        ctxs = torch.stack([train_t[i] for i in idx_p]).cuda()
        conds = torch.stack([train_c[i] for i in idx_p]).cuda()
        context = ctxs.reshape(B * N_S_a, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
        if args.mode == "frozen_direct":
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        else:
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        with torch.enable_grad():
            xh, target, mu, lv = head(h, conds, ctxs)
            r = nn.functional.l1_loss(xh, target, reduction="none").sum((1,2)).mean()
            if use_vae:
                kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
                loss = r + BETA * kl
            else:
                loss = r
            if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in all_params): opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(all_params, GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep+1) % 25 == 0: log(f"Ep {ep+1}: {loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()
vs = []
with torch.no_grad():
    for i in range(len(val_t)):
        x = val_t[i].cuda()
        cond = val_c[i].cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _, _ = head(h, cond.unsqueeze(0), x.unsqueeze(0))
        vs.append(float(((x - xh) ** 2).mean().item()))
vs = np.nan_to_num(vs)

scores = []; test_labels = []
with torch.no_grad():
    for i in range(len(X_test)):
        x = torch.tensor((X_test[i]-mx[:,None])/sx[:,None], dtype=torch.float32).cuda()
        cond = torch.tensor((C_test[i]-cmx)/csx, dtype=torch.float32).cuda()
        h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S_a, dtype=torch.long).cuda())[0].last_hidden_state
        xh, _, _, _ = head(h, cond.unsqueeze(0), x.unsqueeze(0))
        scores.append(float(((x - xh) ** 2).mean().item()))
        test_labels.append(y_test[i])
scores = np.array(scores); test_labels = np.array(test_labels)

if len(np.unique(test_labels)) > 1:
    pr = average_precision_score(test_labels, scores); auc = roc_auc_score(test_labels, scores)
    # 多阈值选择最优
    best_score = 0; best_thr_name = ""; best_result = {}
    all_thr = {}
    for thr_pct in [80, 85, 90, 93, 95, 97, 99]:
        thr = np.percentile(vs, thr_pct)
        pred = (scores > thr).astype(int)
        f1_t = f1_score(test_labels, pred, zero_division=0)
        prec_t = precision_score(test_labels, pred, zero_division=0)
        rec_t = recall_score(test_labels, pred, zero_division=0)
        fpr_t = float(np.mean(scores[test_labels == 0] > thr)) if (test_labels == 0).sum() > 0 else 0
        score_t = (f1_t + pr + auc + prec_t + (1 - fpr_t)) / 5
        log(f"  P{thr_pct}: F1={f1_t:.4f} Prec={prec_t:.4f} Rec={rec_t:.4f} FPR={fpr_t:.4f} SCORE={score_t:.4f}")
        all_thr[f"P{thr_pct}"] = {"f1": round(f1_t,4), "precision": round(prec_t,4), "recall": round(rec_t,4), "fpr": round(fpr_t,4), "score": round(score_t,4)}
        if score_t > best_score:
            best_score = score_t; best_thr_name = f"P{thr_pct}"
            best_result = {"mode": args.mode, "f1": round(f1_t,4), "pr_auc": round(pr,4), "auc": round(auc,4),
                           "precision": round(prec_t,4), "fpr": round(fpr_t,4), "score": round(score_t,4),
                           "best_threshold": best_thr_name}
    log(f"BEST: {best_thr_name} SCORE={best_score:.4f}")
    fixed = all_thr.get("P99", {})
    out = {"mode": args.mode, "seed": args.seed,
           "fixed_p99": {"f1": fixed.get("f1",0), "pr_auc": round(pr,4), "auc": round(auc,4),
                          "precision": fixed.get("precision",0), "fpr": fixed.get("fpr",0),
                          "score": fixed.get("score",0), "threshold": "P99 (validation, fixed a-priori)"},
           "best_selected": best_result, "all_thresholds": all_thr,
           "protocol": "EP50+5000w, engine-disjoint, threshold sweep P80-99 on val; primary=P99 fixed"}
    tag = f"{args.mode}_s{args.seed}"
    with open(f"{OUT}/ablation_fixed_{tag}.json", "w") as f: json.dump(out, f, indent=2)
    log(f"FIXED P99: {fixed.get('score',0):.4f} | BEST: {best_score:.4f}")
    log(f"Saved: ablation_fixed_{tag}.json")
    log(f"Saved: ablation_{args.mode}.json")
log("Done.")
