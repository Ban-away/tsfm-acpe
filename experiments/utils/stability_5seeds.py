# -*- coding: utf-8 -*-
"""5种子稳定性验证：最优配置 W=60/EP=150，ALL指标 mean±std。

配置: W=60, EP=150, lr=0.002, dropout=0.2, wd=0.001, max分数, P95阈值(训练数据)
种子: [42, 123, 456, 789, 2024]
SVM: 确定性（无需多种子），单次运行对比
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
from sklearn.svm import OneClassSVM
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from scipy import stats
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

# 最优配置
W = 60; STR = 60; EP = 150; LR = 0.002; DROPOUT = 0.2; WD = 0.001; BETA = 0.001; BS = 64
SEEDS = [42, 123, 456, 789, 2024]

# 归一化统计
all_X_raw = [adapter.load_unit(u)["X"] for u in tu]
ax = np.concatenate(all_X_raw)
mx = ax.mean(0); sx = ax.std(0) + 1e-6
all_W_raw = [adapter.load_unit(u)["W"] for u in tu]
aw = np.concatenate(all_W_raw)
mw = aw.mean(0); sw = aw.std(0) + 1e-6

# === 数据加载（W=60，配对生成）===
train_pairs = []
for u in tu:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            train_pairs.append((
                (X[t-W+1:t+1] - mx) / sx,
                (Wm[t-W+1:t+1].mean(0) - mw) / sw
            ))
test_data = {}
for u in TEST:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    windows = np.array([(X[t-W+1:t+1] - mx) / sx for t in wt])
    wm_norm = np.array([(Wm[t-W+1:t+1].mean(0) - mw) / sw for t in wt])
    lab = label_row(labels_df, u)
    t_s = int(lab.t_s_row) - ud["first_row"]
    test_data[u] = {"windows": windows, "wm_norm": wm_norm, "wt": wt,
                    "cyc": cyc, "t_s": t_s,
                    "y": (wt + 1) >= t_s,
                    "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
log(f"训练窗: {len(train_pairs)}, W={W}, EP={EP}")

# === 模型 ===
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

# === 训练+评分函数 ===
def run_one_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = iTransVAEFiLM(N_CH, W, 128, 4, 3, 64, 4, DROPOUT).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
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
            loss = r + BETA * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sch.step()

    # 训练集误差（设阈值）
    model.eval()
    train_err = []
    with torch.no_grad():
        for bi in range(0, len(train_x), BS):
            bx = train_x[bi:bi+BS]; bc = train_c[bi:bi+BS]
            xh, _, _ = model(bx, bc)
            sq = (bx - xh) ** 2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    train_err = np.array(train_err)
    thr_p95 = np.percentile(train_err, 95)
    thr_p90 = np.percentile(train_err, 90)

    # 测试集误差
    all_s = []; all_y = []; all_yl = []
    for u in TEST:
        wt_t = torch.tensor(test_data[u]["windows"].transpose(0, 2, 1), dtype=torch.float32).cuda()
        wc_t = torch.tensor(test_data[u]["wm_norm"], dtype=torch.float32).cuda()
        sc = []
        with torch.no_grad():
            for bi in range(0, len(wt_t), BS):
                bx = wt_t[bi:bi+BS]; bc = wc_t[bi:bi+BS]
                xh, _, _ = model(bx, bc)
                sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(test_data[u]["wt"])])
        all_s.extend(sc); all_y.extend(test_data[u]["y"]); all_yl.extend(test_data[u]["yl"])
    all_s = np.array(all_s); all_y = np.array(all_y); all_yl = np.array(all_yl)

    auc_l = roc_auc_score(all_yl, all_s)
    auc_f = roc_auc_score(all_y, all_s)

    # P95 和 P90 两个阈值
    results = {}
    for p_name, thr in [("P95", thr_p95), ("P90", thr_p90)]:
        pred = all_s > thr
        TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
        FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
        prec = TP / (TP + FP) if TP + FP > 0 else 0
        rec = TP / (TP + FN) if TP + FN > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
        fpr = FP / (FP + TN) if FP + TN > 0 else 0
        fnr = FN / (FN + TP) if FN + TP > 0 else 0
        acc = (TP + TN) / (TP + FP + FN + TN)
        n_early = 0
        for u in TEST:
            # 重新计算该unit的分数
            wt_t2 = torch.tensor(test_data[u]["windows"].transpose(0, 2, 1), dtype=torch.float32).cuda()
            wc_t2 = torch.tensor(test_data[u]["wm_norm"], dtype=torch.float32).cuda()
            sc2 = []
            with torch.no_grad():
                for bi in range(0, len(wt_t2), BS):
                    bx = wt_t2[bi:bi+BS]; bc = wc_t2[bi:bi+BS]
                    xh, _, _ = model(bx, bc)
                    sq = (bx - xh) ** 2
                    sc2.extend(sq.mean(2).max(1).values.cpu().numpy())
            sc2 = np.array(sc2[:len(test_data[u]["wt"])])
            cyc = test_data[u]["cyc"]; t_s = test_data[u]["t_s"]; wt = test_data[u]["wt"]
            consec = 0; alarm = -1
            for i, e in enumerate(sc2):
                if e > thr: consec += 1
                else: consec = 0
                if consec >= 3 and alarm < 0: alarm = i
            if alarm >= 0:
                wt_cyc = np.array([cyc[t] for t in wt])
                t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else -1
                d = int(wt_cyc[alarm] - t_s_cyc) if t_s_cyc > 0 else None
                if d is not None and d < 0: n_early += 1
        results[p_name] = {"auc_late": auc_l, "auc_full": auc_f, "f1": f1, "prec": prec,
                           "rec": rec, "fpr": fpr, "fnr": fnr, "acc": acc, "n_early": n_early}

    del model, train_x, train_c; gc.collect(); torch.cuda.empty_cache()
    return results

# === SVM（确定性，单次）===
def run_svm():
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
    train_pca = pca.fit_transform(feat(train_windows))
    svm = OneClassSVM(kernel='linear', nu=0.05, gamma='scale')
    svm.fit(train_pca)
    train_scores = -svm.decision_function(train_pca)
    all_s = []; all_y = []; all_yl = []
    for u in TEST:
        sc = -svm.decision_function(pca.transform(feat(test_data[u]["windows"])))
        all_s.extend(sc); all_y.extend(test_data[u]["y"]); all_yl.extend(test_data[u]["yl"])
    all_s = np.array(all_s); all_y = np.array(all_y); all_yl = np.array(all_yl)
    auc_l = roc_auc_score(all_yl, all_s)
    thr_p80 = np.percentile(train_scores, 80)  # SVM最优
    pred = all_s > thr_p80
    TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
    FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
    prec = TP / (TP + FP) if TP + FP > 0 else 0
    rec = TP / (TP + FN) if TP + FN > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
    fpr = FP / (FP + TN) if FP + TN > 0 else 0
    fnr = FN / (FN + TP) if FN + TP > 0 else 0
    acc = (TP + TN) / (TP + FP + FN + TN)
    return {"auc_late": auc_l, "f1": f1, "prec": prec, "rec": rec,
            "fpr": fpr, "fnr": fnr, "acc": acc}

# ============================================================
# Main
# ============================================================
log(f"\n{'='*60}")
log(f"5种子稳定性验证: W={W}, EP={EP}, lr={LR}, dropout={DROPOUT}, wd={WD}")
log(f"{'='*60}")

all_seed_results = []
for i, seed in enumerate(SEEDS):
    t0 = time.time()
    log(f"\n--- Seed {seed} ({i+1}/5) ---")
    r = run_one_seed(seed)
    all_seed_results.append(r)
    log(f"  P95: AUC={r['P95']['auc_late']:.4f} F1={r['P95']['f1']:.4f} "
        f"FPR={r['P95']['fpr']:.4f} FNR={r['P95']['fnr']:.4f} acc={r['P95']['acc']:.4f} early={r['P95']['n_early']}/4")
    log(f"  P90: AUC={r['P90']['auc_late']:.4f} F1={r['P90']['f1']:.4f} "
        f"FPR={r['P90']['fpr']:.4f} FNR={r['P90']['fnr']:.4f} acc={r['P90']['acc']:.4f} early={r['P90']['n_early']}/4")
    log(f"  耗时: {time.time()-t0:.0f}s")

# === 统计汇总 ===
log(f"\n{'='*70}")
log(f"=== 5种子统计汇总 ===")
log(f"{'='*70}")

for p_name in ["P95", "P90"]:
    log(f"\n--- 阈值: {p_name} ---")
    metrics = ["auc_late", "auc_full", "f1", "prec", "rec", "fpr", "fnr", "acc"]
    log(f"{'指标':<12} {'mean':<10} {'std':<10} {'min':<10} {'max':<10}")
    log("-" * 52)
    stats_dict = {}
    for m in metrics:
        vals = [r[p_name][m] for r in all_seed_results]
        mean_v = np.mean(vals); std_v = np.std(vals)
        min_v = np.min(vals); max_v = np.max(vals)
        stats_dict[m] = {"mean": mean_v, "std": std_v, "min": min_v, "max": max_v}
        log(f"  {m:<12} {mean_v:<10.4f} {std_v:<10.4f} {min_v:<10.4f} {max_v:<10.4f}")
    # 检测延迟
    early_vals = [r[p_name]["n_early"] for r in all_seed_results]
    log(f"  检测延迟      {np.mean(early_vals):<10.1f} {np.std(early_vals):<10.1f} {np.min(early_vals):<10d} {np.max(early_vals):<10d}")

# === SVM对比 ===
log(f"\n{'='*70}")
log(f"=== SVM对比（确定性，单次）===")
svm_r = run_svm()
log(f"  AUC={svm_r['auc_late']:.4f} F1={svm_r['f1']:.4f} FPR={svm_r['fpr']:.4f} "
    f"FNR={svm_r['fnr']:.4f} acc={svm_r['acc']:.4f}")

# === 本方案(mean) vs SVM ===
log(f"\n{'='*70}")
log(f"=== 本方案(mean±std) vs SVM ===")
log(f"{'='*70}")
log(f"{'指标':<12} {'本方案mean':<14} {'±std':<10} {'SVM':<10} {'赢?':<6}")
log("-" * 56)
for p_name in ["P95", "P90"]:
    log(f"\n--- {p_name} ---")
    for m, lower_better in [("auc_late", False), ("f1", False), ("prec", False),
                             ("rec", False), ("fpr", True), ("fnr", True),
                             ("acc", False)]:
        vals = [r[p_name][m] for r in all_seed_results]
        mean_v = np.mean(vals); std_v = np.std(vals)
        svm_v = svm_r[m]
        if lower_better:
            win = "✅" if mean_v < svm_v else "✗"
        else:
            win = "✅" if mean_v > svm_v else "✗"
        log(f"  {m:<12} {mean_v:<14.4f} ±{std_v:<8.4f} {svm_v:<10.4f} {win}")

# === 配对t检验 ===
log(f"\n{'='*70}")
log(f"=== 配对t检验（5种子 vs SVM确定性）===")
log(f"{'='*70}")
for p_name in ["P95"]:
    log(f"\n--- {p_name} ---")
    for m, lower_better in [("auc_late", False), ("f1", False), ("fpr", True), ("fnr", True), ("acc", False)]:
        vals = [r[p_name][m] for r in all_seed_results]
        svm_v = svm_r[m]
        # 单样本t检验（本方案 vs SVM单值）
        t_stat, p_val = stats.ttest_1samp(vals, svm_v)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        log(f"  {m:<12}: t={t_stat:.2f} p={p_val:.4f} {sig}")

# 保存
output = {"seeds": SEEDS, "config": {"W": W, "EP": EP, "lr": LR, "dropout": DROPOUT, "wd": WD},
          "seed_results": all_seed_results, "svm": svm_r}
with open(f"{RES}/stability_5seeds.json", "w") as f:
    json.dump(output, f, indent=2, default=str)
log(f"\n保存: {RES}/stability_5seeds.json")
log("DONE")
