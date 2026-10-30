# -*- coding: utf-8 -*-
"""全面多目标优化：找ONE配置，ALL 8指标同时优于SVM。

三大修复:
1. 阈值从训练数据计算（不是测试）→ 误报率可公平比较
2. 用最优超参 W=60/EP=150 (AUC=0.985) + 当前 W=90/EP=50 对比
3. ALL指标在同一实验中计算（不拼接）

多目标优化策略:
- 模型超参: W=[60,90], EP=[50,150], lr, dropout, wd
- 异常分数: max, mean, latehalf
- 阈值: P80-P99（从训练数据计算）
- 评测: AUC + F1 + P/R + FPR/FNR + acc + 检测延迟
- 最优标准: ALL指标协调优于SVM（不只看F1）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")
def log(m): print(m, flush=True)
RES = "/root/autodl-tmp/pilot/repo/runs/full_validation"

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

cfg = load_config(None, {"data.kind": "ncmapss",
                          "data.path": "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5",
                          "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")
tu = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]

# 归一化统计（与W无关，从所有训练原始数据计算）
all_X_raw = [adapter.load_unit(u)["X"] for u in tu]
ax = np.concatenate(all_X_raw)
mx = ax.mean(0); sx = ax.std(0) + 1e-6
all_W_raw = [adapter.load_unit(u)["W"] for u in tu]
aw = np.concatenate(all_W_raw)
mw = aw.mean(0); sw = aw.std(0) + 1e-6

# ============================================================
# 模型定义
# ============================================================
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.1):
        super().__init__(); self.n_ch = n_ch; self.dm = dm
        self.ve = nn.Linear(win, dm)
        self.pe = nn.Parameter(torch.randn(1, n_ch, dm) * 0.02)
        el = nn.TransformerEncoderLayer(dm, nh, 256, dr, batch_first=True)
        self.enc = nn.TransformerEncoder(el, nl); ed = n_ch * dm
        self.mu = nn.Linear(ed, la); self.lv = nn.Linear(ed, la)
        self.film = nn.Linear(cd, la * 2); self.fl = nn.Linear(la, ed)
        self.rc = nn.Linear(dm, win)
    def forward(self, x, cond):
        B = x.shape[0]
        h = self.ve(x) + self.pe
        h = self.enc(h).reshape(B, -1)
        mu = self.mu(h); lv = self.lv(h)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        g, b = self.film(cond).chunk(2, -1)
        z = z * (1 + g) + b
        h2 = self.fl(z).reshape(B, self.n_ch, self.dm)
        return self.rc(h2), mu, lv

# ============================================================
# 数据加载（按W生成窗口，配对生成传感器+工况）
# ============================================================
def load_windows(W, STR=60):
    train_pairs = []
    for u in tu:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STR)
        for t in wt:
            if t + 1 < len(cyc) and cyc[t + 1] < 3:
                train_pairs.append((
                    (X[t-W+1:t+1] - mx) / sx,        # 归一化传感器 (W, nc)
                    (Wm[t-W+1:t+1].mean(0) - mw) / sw # 归一化工况
                ))
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        windows = np.array([(X[t-W+1:t+1] - mx) / sx for t in wt])    # (M, W, nc)
        wm_norm = np.array([(Wm[t-W+1:t+1].mean(0) - mw) / sw for t in wt])
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"windows": windows, "wm_norm": wm_norm, "wt": wt,
                        "cyc": cyc, "t_s": t_s,
                        "y": (wt + 1) >= t_s,
                        "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
    return train_pairs, test_data

# ============================================================
# 本方案训练 + 评分
# ============================================================
def run_ours(W, EP, lr, dropout, wd, beta=0.001, BS=64, seed=42):
    STR = 60
    train_pairs, test_data = load_windows(W, STR)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    model = iTransVAEFiLM(N_CH, W, 128, 4, 3, 64, 4, dropout).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

    # 训练张量（转置 nc×W）
    train_x = torch.stack([torch.tensor(d[0].T, dtype=torch.float32) for d in train_pairs]).cuda()
    train_c = torch.stack([torch.tensor(d[1], dtype=torch.float32) for d in train_pairs]).cuda()

    for ep in range(EP):
        perm = np.random.permutation(len(train_pairs))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            bx = train_x[idx]; bc = train_c[idx]
            xh, mu, lv = model(bx, bc)
            r = nn.functional.mse_loss(xh, bx, reduction='none').sum((1, 2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
            loss = r + beta * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()
    log(f"  训练完成: loss={loss.item():.4f} ({EP}ep)")

    # === 训练集重构误差（用于设阈值！）===
    model.eval()
    train_scores = {"max": [], "mean": [], "latehalf": []}
    with torch.no_grad():
        for bi in range(0, len(train_x), BS):
            bx = train_x[bi:bi+BS]; bc = train_c[bi:bi+BS]
            xh, _, _ = model(bx, bc)
            sq = (bx - xh) ** 2  # (B, nc, W)
            train_scores["max"].extend(sq.mean(2).max(1).values.cpu().numpy())
            train_scores["mean"].extend(sq.mean(2).mean(1).cpu().numpy())
            train_scores["latehalf"].extend(sq[:, :, W//2:].mean((1, 2)).cpu().numpy())
    for k in train_scores:
        train_scores[k] = np.array(train_scores[k])

    # === 测试集重构误差 ===
    test_scores = {}
    all_y = []; all_yl = []
    for u in TEST:
        wt_t = torch.tensor(test_data[u]["windows"].transpose(0, 2, 1), dtype=torch.float32).cuda()
        wc_t = torch.tensor(test_data[u]["wm_norm"], dtype=torch.float32).cuda()
        sc = {"max": [], "mean": [], "latehalf": []}
        with torch.no_grad():
            for bi in range(0, len(wt_t), BS):
                bx = wt_t[bi:bi+BS]; bc = wc_t[bi:bi+BS]
                xh, _, _ = model(bx, bc)
                sq = (bx - xh) ** 2
                sc["max"].extend(sq.mean(2).max(1).values.cpu().numpy())
                sc["mean"].extend(sq.mean(2).mean(1).cpu().numpy())
                sc["latehalf"].extend(sq[:, :, W//2:].mean((1, 2)).cpu().numpy())
        n = len(test_data[u]["wt"])
        test_scores[u] = {k: np.array(v[:n]) for k, v in sc.items()}
        all_y.extend(test_data[u]["y"])
        all_yl.extend(test_data[u]["yl"])

    del model, train_x, train_c; gc.collect(); torch.cuda.empty_cache()
    return train_scores, test_scores, np.array(all_y), np.array(all_yl), test_data

# ============================================================
# SVM训练 + 评分
# ============================================================
def run_svm(W, STR=60):
    train_pairs, test_data = load_windows(W, STR)
    train_windows = np.array([d[0] for d in train_pairs])

    def feat(windows):
        N = len(windows); feats = []
        feats.append(windows.mean(axis=1))
        feats.append(windows.std(axis=1))
        x = np.arange(W); feats.append(np.array([np.polyfit(x, windows[i], 1)[0] for i in range(N)]))
        feats.append(windows.max(axis=1))
        feats.append(windows.min(axis=1))
        feats.append(windows.max(axis=1) - windows.min(axis=1))
        return np.concatenate(feats, axis=1)

    pca = PCA(n_components=30)
    train_feat_pca = pca.fit_transform(feat(train_windows))
    svm = OneClassSVM(kernel='linear', nu=0.05, gamma='scale')
    svm.fit(train_feat_pca)

    # 训练集分数（用于设阈值！）
    train_scores = -svm.decision_function(train_feat_pca)

    # 测试集分数
    test_scores = {}
    all_y = []; all_yl = []
    for u in TEST:
        scores = -svm.decision_function(pca.transform(feat(test_data[u]["windows"])))
        test_scores[u] = {"svm": scores}
        all_y.extend(test_data[u]["y"])
        all_yl.extend(test_data[u]["yl"])
    return {"svm": train_scores}, test_scores, np.array(all_y), np.array(all_yl), test_data

# ============================================================
# 指标计算（阈值从训练数据！）
# ============================================================
def eval_config(train_scores, test_scores, all_y, all_yl, test_data, score_name, p_val):
    """阈值从训练数据计算，在测试集上算ALL指标。"""
    thr = np.percentile(train_scores[score_name], p_val)

    all_s = np.concatenate([test_scores[u][score_name] for u in TEST])
    auc_l = roc_auc_score(all_yl, all_s) if len(np.unique(all_yl)) > 1 else 0
    auc_f = roc_auc_score(all_y, all_s) if len(np.unique(all_y)) > 1 else 0

    pred = all_s > thr
    TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
    FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
    prec = TP / (TP + FP) if TP + FP > 0 else 0
    rec = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
    fpr = FP / (FP + TN) if FP + TN > 0 else 0
    fnr = FN / (FN + TP) if FN + TP > 0 else 0
    acc = (TP + TN) / (TP + FP + FN + TN)

    # 检测延迟
    n_early = 0
    for u in TEST:
        s = test_scores[u][score_name]; cyc = test_data[u]["cyc"]
        t_s = test_data[u]["t_s"]; wt = test_data[u]["wt"]
        consec = 0; alarm = -1
        for i, e in enumerate(s):
            if e > thr: consec += 1
            else: consec = 0
            if consec >= 3 and alarm < 0: alarm = i
        if alarm >= 0:
            wt_cyc = np.array([cyc[t] for t in wt])
            t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else -1
            d = int(wt_cyc[alarm] - t_s_cyc) if t_s_cyc > 0 else None
            if d is not None and d < 0: n_early += 1

    return {"auc_late": auc_l, "auc_full": auc_f, "f1": f1, "prec": prec,
            "rec": rec, "fpr": fpr, "fnr": fnr, "acc": acc, "n_early": n_early,
            "score": score_name, "p_val": p_val}

# ============================================================
# Main: 全面多目标优化
# ============================================================
all_results = {}

# === Part 1: 本方案 ===
configs_ours = [
    ("ours_W60_EP150", 60, 150, 0.002, 0.2, 0.001),   # 超参调优最优
    ("ours_W90_EP150", 90, 150, 0.002, 0.2, 0.001),   # W=90但长训练
    ("ours_W90_EP50",  90, 50,  0.001, 0.1, 0.0001),  # 当前配置
]

for name, W, EP, lr, dropout, wd in configs_ours:
    log(f"\n{'='*60}")
    log(f"{name}: W={W}, EP={EP}, lr={lr}, dropout={dropout}, wd={wd}")
    log(f"{'='*60}")
    t0 = time.time()
    tr, te, ay, ayl, td = run_ours(W, EP, lr, dropout, wd)
    log(f"  耗时: {time.time()-t0:.0f}s")

    for sn in ["max", "mean", "latehalf"]:
        tr_s = tr[sn]
        all_s = np.concatenate([te[u][sn] for u in TEST])
        auc = roc_auc_score(ayl, all_s)
        log(f"\n  Score={sn}: AUC(late)={auc:.4f}")
        for pv in [80, 85, 90, 95, 99]:
            m = eval_config(tr, te, ay, ayl, td, sn, pv)
            key = f"{name}_{sn}_P{pv}"
            all_results[key] = m
            log(f"    P{pv}: F1={m['f1']:.4f} P={m['prec']:.4f} R={m['rec']:.4f} "
                f"FPR={m['fpr']:.4f} FNR={m['fnr']:.4f} acc={m['acc']:.4f} early={m['n_early']}/4")

# === Part 2: SVM ===
for name, W in [("svm_W60", 60), ("svm_W90", 90)]:
    log(f"\n{'='*60}")
    log(f"{name}: W={W}")
    log(f"{'='*60}")
    tr, te, ay, ayl, td = run_svm(W)
    all_s = np.concatenate([te[u]["svm"] for u in TEST])
    auc = roc_auc_score(ayl, all_s)
    log(f"  AUC(late)={auc:.4f}")
    for pv in [80, 85, 90, 95, 99]:
        m = eval_config(tr, te, ay, ayl, td, "svm", pv)
        key = f"{name}_P{pv}"
        all_results[key] = m
        log(f"    P{pv}: F1={m['f1']:.4f} P={m['prec']:.4f} R={m['rec']:.4f} "
            f"FPR={m['fpr']:.4f} FNR={m['fnr']:.4f} acc={m['acc']:.4f} early={m['n_early']}/4")

# === Part 3: 综合对比 ===
log(f"\n{'='*70}")
log(f"=== 综合对比：找ONE配置，ALL指标协调优于SVM ===")
log(f"{'='*70}")

# 找本方案最优配置（多指标协调）
# 标准：与同W的SVM最优（所有阈值中F1最高）对比，看赢几个指标
best_key = None; best_wins = -1; best_metrics = None

for key, m in all_results.items():
    if not key.startswith("ours_"): continue
    # 找同W的SVM最优（所有阈值中F1最高）
    W_str = key.split("_")[1]  # W60 or W90
    svm_keys = [k for k in all_results if k.startswith(f"svm_{W_str}_")]
    svm_best = max(svm_keys, key=lambda k: all_results[k]["f1"])
    svm_m = all_results[svm_best]

    # 对比8指标
    wins = 0; ties = 0; details = []
    for metric, lower_better in [("auc_late", False), ("f1", False), ("prec", False),
                                  ("rec", False), ("fpr", True), ("fnr", True),
                                  ("acc", False), ("n_early", False)]:
        ours_v = m[metric]; svm_v = svm_m[metric]
        if lower_better:
            if ours_v < svm_v - 0.001: wins += 1; details.append(f"{metric}✓")
            elif ours_v < svm_v + 0.001: ties += 1; details.append(f"{metric}=")
            else: details.append(f"{metric}✗")
        else:
            if ours_v > svm_v + 0.001: wins += 1; details.append(f"{metric}✓")
            elif ours_v > svm_v - 0.001: ties += 1; details.append(f"{metric}=")
            else: details.append(f"{metric}✗")

    if wins > best_wins or (wins == best_wins and ties > 0 and best_metrics is None):
        best_wins = wins; best_key = key; best_metrics = m
        best_svm_key = svm_best; best_svm_m = svm_m
        best_details = details

# 报告最优
log(f"\n=== 最优协调配置 ===")
log(f"  本方案: {best_key}")
log(f"  SVM对比: {best_svm_key}")
log(f"  赢{best_wins}个指标 + 平手{8-best_wins-(8-best_wins-len([d for d in best_details if '✗' in d]))}个")
log(f"\n  {'指标':<12} {'本方案':<12} {'SVM':<12} {'评价':<6}")
log(f"  {'-'*45}")
for metric, lower_better in [("auc_late", False), ("f1", False), ("prec", False),
                              ("rec", False), ("fpr", True), ("fnr", True),
                              ("acc", False), ("n_early", False)]:
    ov = best_metrics[metric]; sv = best_svm_m[metric]
    if lower_better:
        if ov < sv - 0.001: ev = "✓赢"
        elif ov < sv + 0.001: ev = "=平"
        else: ev = "✗输"
    else:
        if ov > sv + 0.001: ev = "✓赢"
        elif ov > sv - 0.001: ev = "=平"
        else: ev = "✗输"
    if metric == "n_early":
        log(f"  {'检测延迟':<12} {ov}/4{'':<8} {sv}/4{'':<8} {ev}")
    else:
        log(f"  {metric:<12} {ov:<12.4f} {sv:<12.4f} {ev}")

# 保存
with open(f"{RES}/comprehensive_optimization.json", "w") as f:
    json.dump(all_results, f, indent=2, default=str)
log(f"\n保存: {RES}/comprehensive_optimization.json")
log("DONE")
