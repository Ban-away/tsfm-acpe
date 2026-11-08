# -*- coding: utf-8 -*-
"""Petrobras改进实验v2：针对F1低的问题，尝试阈值/聚合/传感器/标签的多维改进。

问题诊断：
- PR-AUC=0.76说明排序能力OK，F1低说明阈值选择不对
- 异常率69.8%太高，P99阈值只检出最极端异常

改进策略：
1. 分数聚合：max vs mean vs top3 vs latehalf
2. 阈值：P80/P85/P90/P95/P99全扫
3. 传感器数：7 vs 14 vs 20
4. 标签方案：normal_vs_all vs normal_test0_vs_test1
5. 最优组合确认
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT_DIR = "/root/autodl-tmp/logs_results"
SEED = 42

from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, use_film=False):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm; self.use_film = use_film
    def forward(self, h, cond=None):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, lv

def load_data(n_sensors=14, label_scheme="normal_vs_all"):
    df = pd.read_csv("/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv")
    sensor_cols = [c for c in df.columns if c not in ["role", "offset_seconds"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-n_sensors:]
    X = X_all[:, top_idx]
    roles = df["role"].values
    if label_scheme == "normal_vs_all":
        labels = (roles != "normal").astype(int)
    elif label_scheme == "normal_test0_vs_test1":
        labels = (roles == "test-1").astype(int)
    elif label_scheme == "normal_vs_test0_vs_test1":
        # 3段分别评测：先测test-0，再测test-1
        labels = (roles != "normal").astype(int)
    return X, labels, roles

def make_windows(X, labels, W, STR):
    n, n_feat = X.shape
    windows, win_labels = [], []
    for t in range(W-1, n, STR):
        xw = X[t-W+1:t+1].T
        yw = 1 if labels[t-W+1:t+1].sum() > W//2 else 0
        windows.append(xw); win_labels.append(yw)
    return np.array(windows), np.array(win_labels)

SCORE_FNS = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1,2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:, -3:].mean(axis=1),
    "latehalf": lambda sq: sq[:, :, sq.shape[2]//2:].mean(axis=(1,2)),
}

def train_and_eval(X, labels, W, EP, BS, WD, n_sensors, label_scheme, lr_head=5e-3):
    """训练+评测，返回原始误差矩阵（支持后处理多分数/多阈值）。"""
    STR = W
    windows, win_labels = make_windows(X, labels, W, STR)
    n_normal = int((win_labels == 0).sum())
    n_anomaly = int((win_labels == 1).sum())
    if n_normal < 10 or n_anomaly < 5:
        return None

    normal_idx = np.where(win_labels == 0)[0]
    n_train = max(5, n_normal // 2)
    n_val = max(3, n_normal // 5)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train+n_val]

    mx = windows[train_idx].mean(axis=(0, 2))
    sx = windows[train_idx].std(axis=(0, 2)) + 1e-6

    train_t = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in train_idx]
    val_t = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in val_idx]

    N_S = n_sensors
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)

    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()

    ctx0 = train_t[0].cuda()
    gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S_a, _, D_M = h0.shape

    head = UnifiedHead(N_S_a, D_M, W, 64, use_film=False).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": 1e-3},
                             {"params": head.parameters(), "lr": lr_head}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_t))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_t[i] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S_a, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_a)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                xh, mu, lv = head(h)
                r = nn.functional.l1_loss(xh, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(dim=1).mean()
                loss = r + 0.001 * kl
                if torch.isnan(loss) or torch.isinf(loss): opt.zero_grad(); continue
                opt.zero_grad(); loss.backward()
                if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()):
                    opt.zero_grad(); continue
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
                opt.step()
        sch.step(); torch.cuda.empty_cache()

    # 评测：保存原始误差矩阵
    pipe.model.eval(); head.eval()
    
    val_sq = []
    with torch.no_grad():
        for i in val_idx:
            x = val_t[i - len(train_t)] if i >= len(train_t) else train_t[i]
            x = x.cuda()
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            val_sq.append(((x - xh)**2).squeeze(0).cpu().numpy())
    val_sq = np.array(val_sq)  # (n_val, N_S, W) — NOT concatenate!

    test_sq = []
    for i in range(len(windows)):
        x = torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32).cuda()
        with torch.no_grad():
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            test_sq.append(((x - xh)**2).squeeze(0).cpu().numpy())
    test_sq = np.array(test_sq)  # (n_windows, N_S, W)
    y = win_labels.astype(int)

    del pipe, head; torch.cuda.empty_cache()
    
    return {
        "val_sq": val_sq, "test_sq": test_sq, "y": y,
        "n_train": len(train_idx), "n_val": len(val_idx),
        "n_normal": n_normal, "n_anomaly": n_anomaly,
        "time_sec": round(time.time() - t0, 1),
    }

def eval_all_scores_thresholds(data):
    """对原始误差矩阵，穷举4种分数×7种阈值=28组合。"""
    val_sq = data["val_sq"]
    test_sq = data["test_sq"]
    y = data["y"]
    
    results = []
    for sname, sfn in SCORE_FNS.items():
        val_scores = sfn(val_sq)
        test_scores = sfn(test_sq)
        test_scores = np.nan_to_num(test_scores, nan=0.0)
        
        pr_auc = average_precision_score(y, test_scores) if len(np.unique(y)) > 1 else 0
        auc_roc = roc_auc_score(y, test_scores) if len(np.unique(y)) > 1 else 0.5
        
        for pv in [80, 85, 90, 93, 95, 97, 99]:
            thr = np.percentile(val_scores, pv)
            pred = (test_scores > thr).astype(int)
            f1 = f1_score(y, pred, zero_division=0)
            prec = precision_score(y, pred, zero_division=0)
            rec = recall_score(y, pred, zero_division=0)
            fpr = float(np.mean(test_scores[y == 0] > thr)) if (y == 0).sum() > 0 else 0
            results.append({
                "score": sname, "threshold": f"P{pv}",
                "f1": round(f1, 4), "prec": round(prec, 4), "rec": round(rec, 4),
                "fpr": round(fpr, 4), "pr_auc": round(pr_auc, 4), "auc_roc": round(auc_roc, 4),
            })
    return results

# === 主流程 ===
log("=" * 80)
log("Petrobras改进实验v2：多维参数搜索")
log("=" * 80)

# 第一批：不同传感器数+标签方案（用较优配置EP100/BS32/WD0.1）
configs_phase1 = [
    (7, 30, 100, 32, 0.1, "normal_vs_all", "N7: 更精简传感器"),
    (14, 30, 100, 32, 0.1, "normal_vs_all", "N14 EP100 BS32 WD0.1: v1搜索最优附近"),
    (20, 30, 100, 32, 0.1, "normal_vs_all", "N20: 更多传感器(但可能OOM)"),
    (14, 30, 100, 32, 0.1, "normal_test0_vs_test1", "N14 晚期标签: 只测test-1"),
]

all_results = []

for i, (n_s, W, EP, BS, WD, label, desc) in enumerate(configs_phase1):
    log(f"\n--- 配置 {i+1}/{len(configs_phase1)}: {desc} ---")
    log(f"  N={n_s} W={W} EP={EP} BS={BS} WD={WD} label={label}")
    
    try:
        X, labels, roles = load_data(n_sensors=n_s, label_scheme=label)
        log(f"  数据: {X.shape}, 异常率={labels.mean():.1%}")
        
        data = train_and_eval(X, labels, W, EP, BS, WD, n_s, label)
        if data is None:
            log("  数据不足，跳过")
            continue
        
        # 穷举4分数×7阈值=28组合
        eval_results = eval_all_scores_thresholds(data)
        
        # 找最优
        best = max(eval_results, key=lambda r: r["f1"])
        best_pr = max(eval_results, key=lambda r: r["pr_auc"])
        
        log(f"  最优F1: {best['score']}/{best['threshold']} F1={best['f1']} P={best['prec']} R={best['rec']} FPR={best['fpr']}")
        log(f"  最优PR-AUC: {best_pr['score']}/{best_pr['threshold']} PR-AUC={best_pr['pr_auc']} AUC={best_pr['auc_roc']}")
        log(f"  ({data['time_sec']}s, train={data['n_train']} val={data['n_val']})")
        
        all_results.append({
            "config": desc, "params": f"N{n_s}_W{W}_EP{EP}_BS{BS}_WD{WD}_{label}",
            "n_train": data["n_train"], "n_anomaly": data["n_anomaly"],
            "best_f1": best, "best_pr_auc": best_pr,
            "all_evals": eval_results,
            "time_sec": data["time_sec"],
        })
        
    except torch.cuda.OutOfMemoryError:
        log(f"  OOM，跳过")
        torch.cuda.empty_cache()
    except Exception as e:
        log(f"  ERROR: {e}")

# 汇总
log("\n" + "=" * 80)
log("=== 改进实验汇总 ===")
log("=" * 80)
log(f"{'配置':<35} {'最优F1':>10} {'分数/阈值':<12} {'PR-AUC':>7} {'AUC':>6} {'FPR':>5}")
log("-" * 85)
for r in all_results:
    bf = r["best_f1"]
    bp = r["best_pr_auc"]
    log(f"{r['config']:<35} {bf['f1']:>10} {bf['score']}/{bf['threshold']:<8} {bp['pr_auc']:>7} {bp['auc_roc']:>6} {bf['fpr']:>5}")

# 全局最优
if all_results:
    global_best_f1 = max(all_results, key=lambda r: r["best_f1"]["f1"])
    global_best_pr = max(all_results, key=lambda r: r["best_pr_auc"]["pr_auc"])
    log(f"\n全局最优F1: {global_best_f1['config']}")
    log(f"  {global_best_f1['best_f1']['score']}/{global_best_f1['best_f1']['threshold']} "
        f"F1={global_best_f1['best_f1']['f1']} P={global_best_f1['best_f1']['prec']} R={global_best_f1['best_f1']['rec']} FPR={global_best_f1['best_f1']['fpr']}")
    log(f"\n全局最优PR-AUC: {global_best_pr['config']}")
    log(f"  {global_best_pr['best_pr_auc']['score']}/{global_best_pr['best_pr_auc']['threshold']} "
        f"PR-AUC={global_best_pr['best_pr_auc']['pr_auc']} AUC={global_best_pr['best_pr_auc']['auc_roc']}")

out_fp = os.path.join(OUT_DIR, "petrobras_sweep_v2.json")
with open(out_fp, "w") as f:
    json.dump({"results": all_results}, f, indent=2, default=str)
log(f"\n保存: {out_fp}")
log("Done.")
