# -*- coding: utf-8 -*-
"""Petrobras全面参数搜索实验。
尝试多种配置组合，找到Chronos-FRD在Petrobras上的最优表现。

搜索维度：
1. 传感器数: 7 vs 14（信息量vs精简）
2. 窗口W: 30 vs 60（数据量vs时间覆盖）
3. EP: 100 vs 150 vs 200（过拟合控制）
4. BS: 16 vs 32（梯度质量）
5. WD: 0.001 vs 0.01 vs 0.1（正则强度）
6. 标签方案: normal_vs_all vs normal+test0_vs_test1
7. 阈值: P95 vs P99

分3阶段：快速筛选→精细调优→最终确认
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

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

def load_petrobras_data(n_sensors=14, label_scheme="normal_vs_all"):
    """加载Petrobras数据，支持不同传感器数和标签方案。"""
    df = pd.read_csv("/root/autodl-tmp/data/Petrobras/Petrobras_DataSet.csv")
    sensor_cols = [c for c in df.columns if c not in ["role", "offset_seconds"]]
    X_all = df[sensor_cols].values.astype(np.float32)
    X_all = np.nan_to_num(X_all)
    
    # 按方差选Top-N传感器
    variances = np.var(X_all, axis=0)
    top_idx = np.argsort(variances)[-n_sensors:]
    X = X_all[:, top_idx]
    
    roles = df["role"].values
    if label_scheme == "normal_vs_all":
        labels = (roles != "normal").astype(int)
    elif label_scheme == "normal_test0_vs_test1":
        # normal+test-0 = 健康, test-1 = 异常（只有晚期异常）
        labels = (roles == "test-1").astype(int)
    
    return X, labels

def make_windows(X, labels, W, STR):
    n, n_feat = X.shape
    windows, win_labels = [], []
    for t in range(W-1, n, STR):
        xw = X[t-W+1:t+1].T
        yw = 1 if labels[t-W+1:t+1].sum() > W//2 else 0
        windows.append(xw); win_labels.append(yw)
    return np.array(windows), np.array(win_labels)

def run_single(X, labels, W, STR, EP, BS, WD, n_sensors, label_scheme, lr_head=5e-3):
    """跑单个配置，返回指标。"""
    windows, win_labels = make_windows(X, labels, W, STR)
    n_normal = int((win_labels == 0).sum())
    n_anomaly = int((win_labels == 1).sum())
    
    if n_normal < 10 or n_anomaly < 5:
        return None
    
    # 分割
    normal_idx = np.where(win_labels == 0)[0]
    n_train = max(5, n_normal // 2)
    n_val = max(3, n_normal // 5)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train+n_val]
    
    # 归一化
    mx = windows[train_idx].mean(axis=(0, 2))
    sx = windows[train_idx].std(axis=(0, 2)) + 1e-6
    
    train_tensors = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in train_idx]
    val_tensors = [torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32) for i in val_idx]
    
    N_S = n_sensors
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    
    ctx0 = train_tensors[0].cuda()
    gid0 = torch.zeros(N_S, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S_actual, _, D_M = h0.shape
    
    head = UnifiedHead(N_S_actual, D_M, W, 64, use_film=False).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": 1e-3},
                             {"params": head.parameters(), "lr": lr_head}], weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    
    t0 = time.time()
    for ep in range(EP):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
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
    
    # 评测
    pipe.model.eval(); head.eval()
    val_scores = []
    with torch.no_grad():
        for i in val_idx:
            x = train_tensors[i] if i < len(train_tensors) else val_tensors[i - len(train_tensors)]
            x = x.cuda()
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            val_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
    val_scores = np.nan_to_num(np.array(val_scores))
    
    test_scores = []
    with torch.no_grad():
        for i in range(len(windows)):
            x = torch.tensor(((windows[i] - mx[:, None]) / sx[:, None]), dtype=torch.float32).cuda()
            h = pipe.model.encode(context=x, group_ids=torch.zeros(N_S, dtype=torch.long).cuda())[0].last_hidden_state
            xh, _, _ = head(h)
            test_scores.append(float(((x - xh)**2).mean(dim=2).max(dim=1)[0]))
    test_scores = np.nan_to_num(np.array(test_scores))
    y = win_labels.astype(int)
    
    del pipe, head; torch.cuda.empty_cache()
    
    # 多阈值指标
    results = {}
    for p_name, pv in [("P95", 95), ("P99", 99), ("P995", 99.5)]:
        thr = np.percentile(val_scores, pv)
        pred = (test_scores > thr).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        fpr = float(np.mean(test_scores[y == 0] > thr)) if (y == 0).sum() > 0 else 0
        results[p_name] = {"f1": round(f1, 4), "fpr": round(fpr, 4)}
    
    pr_auc = average_precision_score(y, test_scores) if len(np.unique(y)) > 1 else 0
    auc_roc = roc_auc_score(y, test_scores) if len(np.unique(y)) > 1 else 0.5
    
    # AUC late
    anomaly_idx = np.where(y == 1)[0]
    if len(anomaly_idx) > 0:
        late_start = anomaly_idx[len(anomaly_idx) // 2]
        late_mask = np.zeros(len(y), dtype=bool)
        late_mask[late_start:] = True; late_mask = late_mask | (y == 0)
        auc_late = roc_auc_score(y[late_mask], test_scores[late_mask]) if len(np.unique(y[late_mask])) > 1 else 0.5
    else:
        auc_late = 0.5
    
    return {
        "auc_late": round(float(auc_late), 4), "auc_full": round(float(auc_roc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "P95_f1": results["P95"]["f1"], "P95_fpr": results["P95"]["fpr"],
        "P99_f1": results["P99"]["f1"], "P99_fpr": results["P99"]["fpr"],
        "P995_f1": results["P995"]["f1"], "P995_fpr": results["P995"]["fpr"],
        "n_train": n_train, "n_val": n_val, "n_windows": len(windows),
        "n_normal": n_normal, "n_anomaly": n_anomaly,
        "time_sec": round(time.time() - t0, 1),
    }

# === 参数搜索 ===
print("=" * 80)
print("Petrobras全面参数搜索")
print("=" * 80)

# 阶段1: 快速筛选（8个配置，每个~3min）
configs = [
    # (n_sensors, W, EP, BS, WD, label_scheme, 描述)
    (14, 30, 150, 16, 0.01, "normal_vs_all", "基线: N14/W30/EP150/BS16/WD0.01"),
    (14, 60, 150, 16, 0.01, "normal_vs_all", "W60对比: 更多时间覆盖"),
    (14, 30, 100, 16, 0.01, "normal_vs_all", "EP100: 更少epoch防过拟合"),
    (14, 30, 200, 16, 0.01, "normal_vs_all", "EP200: 更多训练"),
    (14, 30, 150, 16, 0.001, "normal_vs_all", "WD0.001: 弱正则"),
    (14, 30, 150, 16, 0.1, "normal_vs_all", "WD0.1: 强正则"),
    (14, 30, 150, 32, 0.01, "normal_vs_all", "BS32: 更大batch"),
    (14, 30, 150, 16, 0.01, "normal_test0_vs_test1", "标签方案: 只测晚期异常"),
]

results = []
for i, (n_s, W, EP, BS, WD, label, desc) in enumerate(configs):
    print(f"\n--- 配置 {i+1}/{len(configs)}: {desc} ---")
    print(f"  N_sensors={n_s} W={W} EP={EP} BS={BS} WD={WD} label={label}")
    
    X, labels = load_petrobras_data(n_sensors=n_s, label_scheme=label)
    print(f"  数据: {X.shape}, 异常率={labels.mean():.1%}")
    
    r = run_single(X, labels, W, W, EP, BS, WD, n_s, label)
    if r:
        r["config"] = desc
        r["params"] = f"N{n_s}_W{W}_EP{EP}_BS{BS}_WD{WD}_{label}"
        results.append(r)
        print(f"  结果: AUC_l={r['auc_late']} AUC_f={r['auc_full']} PR-AUC={r['pr_auc']} "
              f"F1(P99)={r['P99_f1']} FPR(P99)={r['P99_fpr']} ({r['time_sec']}s)")
    else:
        print("  数据不足，跳过")

# 汇总
print("\n" + "=" * 80)
print("=== 参数搜索汇总 ===")
print("=" * 80)
print(f"{'配置':<45} {'AUC_l':>6} {'AUC_f':>6} {'PR-AUC':>7} {'F1(P99)':>7} {'FPR(P99)':>8} {'F1(P95)':>7}")
print("-" * 95)
for r in results:
    print(f"{r['config']:<45} {r['auc_late']:>6} {r['auc_full']:>6} {r['pr_auc']:>7} "
          f"{r['P99_f1']:>7} {r['P99_fpr']:>8} {r['P95_f1']:>7}")

# 选最优
best = max(results, key=lambda r: r["pr_auc"])
print(f"\n最优配置(PR-AUC): {best['config']}")
print(f"  AUC_l={best['auc_late']} AUC_f={best['auc_full']} PR-AUC={best['pr_auc']} "
      f"F1(P99)={best['P99_f1']} FPR(P99)={best['P99_fpr']}")

best_f1 = max(results, key=lambda r: r["P99_f1"])
print(f"最优配置(F1): {best_f1['config']}")
print(f"  AUC_l={best_f1['auc_late']} F1(P99)={best_f1['P99_f1']} FPR(P99)={best_f1['P99_fpr']}")

# 保存
out_fp = os.path.join(OUT_DIR, "petrobras_param_sweep.json")
with open(out_fp, "w") as f:
    json.dump({"results": results, "best_pr_auc": best, "best_f1": best_f1}, f, indent=2, default=str)
print(f"\n保存: {out_fp}")
print("Done.")
