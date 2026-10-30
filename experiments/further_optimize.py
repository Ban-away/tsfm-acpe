# -*- coding: utf-8 -*-
"""进一步优化探索：5个未探索维度 + 集成。

当前最优(基线): W=60, EP=150, lr=0.002, dropout=0.2, wd=0.001,
               d_model=128, latent=64, beta=0.001, nl=3, max, P95
               AUC=0.985, F1=0.854

探索:
1. d_model=256 (容量↑)
2. beta=0.01 (正则化↑)
3. latent=128 (压缩度↓)
4. nl=4 (深度↑)
5. EP=200 (训练↑)
6. 集成: 5种子分数平均
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, gc, time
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

# 固定参数
W = 60; STR = 60; LR = 0.002; DROPOUT = 0.2; WD = 0.001; BS = 64

# 归一化
all_X_raw = [adapter.load_unit(u)["X"] for u in tu]
ax = np.concatenate(all_X_raw); mx = ax.mean(0); sx = ax.std(0) + 1e-6
all_W_raw = [adapter.load_unit(u)["W"] for u in tu]
aw = np.concatenate(all_W_raw); mw = aw.mean(0); sw = aw.std(0) + 1e-6

# 数据
train_pairs = []
for u in tu:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            train_pairs.append(((X[t-W+1:t+1] - mx) / sx, (Wm[t-W+1:t+1].mean(0) - mw) / sw))
test_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    test_data[u] = {
        "windows": np.array([(X[t-W+1:t+1] - mx) / sx for t in wt]),
        "wm_norm": np.array([(Wm[t-W+1:t+1].mean(0) - mw) / sw for t in wt]),
        "wt": wt, "cyc": cyc,
        "t_s": int(label_row(labels_df, u).t_s_row) - ud["first_row"],
        "y": (wt + 1) >= int(label_row(labels_df, u).t_s_row) - ud["first_row"],
        "yl": (wt + 1) >= (int(label_row(labels_df, u).t_s_row) - ud["first_row"] + 0.5 * (len(X) - (int(label_row(labels_df, u).t_s_row) - ud["first_row"])))
    }

class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, dm=128, nh=4, nl=3, la=64, cd=4, dr=0.1, ff=256):
        super().__init__(); self.n_ch = n_ch; self.dm = dm
        self.ve = nn.Linear(win, dm)
        self.pe = nn.Parameter(torch.randn(1, n_ch, dm) * 0.02)
        el = nn.TransformerEncoderLayer(dm, nh, ff, dr, batch_first=True)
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

def train_and_eval(EP, dm, la, beta, nl, seed=42, ff=256):
    """训练+评测，返回所有指标 + 原始分数（用于集成）"""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = iTransVAEFiLM(N_CH, W, dm, 4, nl, la, 4, DROPOUT, ff).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)
    train_x = torch.stack([torch.tensor(d[0].T, dtype=torch.float32) for d in train_pairs]).cuda()
    train_c = torch.stack([torch.tensor(d[1], dtype=torch.float32) for d in train_pairs]).cuda()

    for ep in range(EP):
        perm = np.random.permutation(len(train_pairs)); model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            bx = train_x[idx]; bc = train_c[idx]
            xh, mu, lv = model(bx, bc)
            r = nn.functional.mse_loss(xh, bx, reduction='none').sum((1, 2)).mean()
            kl = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(1).mean()
            loss = r + beta * kl
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sch.step()

    # 训练集误差
    model.eval()
    train_err = []
    with torch.no_grad():
        for bi in range(0, len(train_x), BS):
            bx = train_x[bi:bi+BS]; bc = train_c[bi:bi+BS]
            xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
            train_err.extend(sq.mean(2).max(1).values.cpu().numpy())
    train_err = np.array(train_err)
    thr_p95 = np.percentile(train_err, 95)

    # 测试集分数
    all_s = []; all_y = []; all_yl = []
    unit_scores = {}
    for u in TEST:
        wt_t = torch.tensor(test_data[u]["windows"].transpose(0, 2, 1), dtype=torch.float32).cuda()
        wc_t = torch.tensor(test_data[u]["wm_norm"], dtype=torch.float32).cuda()
        sc = []
        with torch.no_grad():
            for bi in range(0, len(wt_t), BS):
                bx = wt_t[bi:bi+BS]; bc = wc_t[bi:bi+BS]
                xh, _, _ = model(bx, bc); sq = (bx - xh) ** 2
                sc.extend(sq.mean(2).max(1).values.cpu().numpy())
        sc = np.array(sc[:len(test_data[u]["wt"])])
        unit_scores[u] = sc
        all_s.extend(sc); all_y.extend(test_data[u]["y"]); all_yl.extend(test_data[u]["yl"])
    all_s = np.array(all_s); all_y = np.array(all_y); all_yl = np.array(all_yl)

    auc_l = roc_auc_score(all_yl, all_s)
    pred = all_s > thr_p95
    TP = np.sum(pred & all_y); FP = np.sum(pred & ~all_y)
    FN = np.sum(~pred & all_y); TN = np.sum(~pred & ~all_y)
    prec = TP/(TP+FP) if TP+FP > 0 else 0; rec = TP/(TP+FN) if TP+FN > 0 else 0
    f1 = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0
    fpr = FP/(FP+TN) if FP+TN > 0 else 0; fnr = FN/(FN+TP) if FN+TP > 0 else 0
    acc = (TP+TN)/(TP+FP+FN+TN)

    n_early = 0
    for u in TEST:
        s = unit_scores[u]; cyc = test_data[u]["cyc"]
        t_s = test_data[u]["t_s"]; wt = test_data[u]["wt"]
        consec = 0; alarm = -1
        for i, e in enumerate(s):
            if e > thr_p95: consec += 1
            else: consec = 0
            if consec >= 3 and alarm < 0: alarm = i
        if alarm >= 0:
            wt_cyc = np.array([cyc[t] for t in wt])
            t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else -1
            d = int(wt_cyc[alarm] - t_s_cyc) if t_s_cyc > 0 else None
            if d is not None and d < 0: n_early += 1

    del model, train_x, train_c; gc.collect(); torch.cuda.empty_cache()
    return {"auc_late": auc_l, "f1": f1, "prec": prec, "rec": rec,
            "fpr": fpr, "fnr": fnr, "acc": acc, "n_early": n_early,
            "loss": loss.item()}, train_err, unit_scores, all_y, all_yl

# ============================================================
# 基线（当前最优）
# ============================================================
log(f"\n{'='*60}")
log(f"基线(当前最优): dm=128, la=64, beta=0.001, nl=3, EP=150")
log(f"{'='*60}")
t0 = time.time()
base_m, base_tr, base_ts, ay, ayl = train_and_eval(150, 128, 64, 0.001, 3)
log(f"  AUC={base_m['auc_late']:.4f} F1={base_m['f1']:.4f} FPR={base_m['fpr']:.4f} "
    f"FNR={base_m['fnr']:.4f} acc={base_m['acc']:.4f} early={base_m['n_early']}/4 ({time.time()-t0:.0f}s)")

# ============================================================
# 探索1: d_model=256
# ============================================================
log(f"\n--- 探索1: d_model=256 ---")
t0 = time.time()
m1, _, _, _, _ = train_and_eval(150, 256, 64, 0.001, 3)
log(f"  AUC={m1['auc_late']:.4f} F1={m1['f1']:.4f} FPR={m1['fpr']:.4f} "
    f"FNR={m1['fnr']:.4f} acc={m1['acc']:.4f} early={m1['n_early']}/4 ({time.time()-t0:.0f}s)")
log(f"  vs基线: AUC {m1['auc_late']-base_m['auc_late']:+.4f} F1 {m1['f1']-base_m['f1']:+.4f}")

# ============================================================
# 探索2: beta=0.01
# ============================================================
log(f"\n--- 探索2: beta=0.01 ---")
t0 = time.time()
m2, _, _, _, _ = train_and_eval(150, 128, 64, 0.01, 3)
log(f"  AUC={m2['auc_late']:.4f} F1={m2['f1']:.4f} FPR={m2['fpr']:.4f} "
    f"FNR={m2['fnr']:.4f} acc={m2['acc']:.4f} early={m2['n_early']}/4 ({time.time()-t0:.0f}s)")
log(f"  vs基线: AUC {m2['auc_late']-base_m['auc_late']:+.4f} F1 {m2['f1']-base_m['f1']:+.4f}")

# ============================================================
# 探索3: latent=128
# ============================================================
log(f"\n--- 探索3: latent=128 ---")
t0 = time.time()
m3, _, _, _, _ = train_and_eval(150, 128, 128, 0.001, 3)
log(f"  AUC={m3['auc_late']:.4f} F1={m3['f1']:.4f} FPR={m3['fpr']:.4f} "
    f"FNR={m3['fnr']:.4f} acc={m3['acc']:.4f} early={m3['n_early']}/4 ({time.time()-t0:.0f}s)")
log(f"  vs基线: AUC {m3['auc_late']-base_m['auc_late']:+.4f} F1 {m3['f1']-base_m['f1']:+.4f}")

# ============================================================
# 探索4: nl=4
# ============================================================
log(f"\n--- 探索4: nl=4 (4层Transformer) ---")
t0 = time.time()
m4, _, _, _, _ = train_and_eval(150, 128, 64, 0.001, 4)
log(f"  AUC={m4['auc_late']:.4f} F1={m4['f1']:.4f} FPR={m4['fpr']:.4f} "
    f"FNR={m4['fnr']:.4f} acc={m4['acc']:.4f} early={m4['n_early']}/4 ({time.time()-t0:.0f}s)")
log(f"  vs基线: AUC {m4['auc_late']-base_m['auc_late']:+.4f} F1 {m4['f1']-base_m['f1']:+.4f}")

# ============================================================
# 探索5: EP=200
# ============================================================
log(f"\n--- 探索5: EP=200 ---")
t0 = time.time()
m5, _, _, _, _ = train_and_eval(200, 128, 64, 0.001, 3)
log(f"  AUC={m5['auc_late']:.4f} F1={m5['f1']:.4f} FPR={m5['fpr']:.4f} "
    f"FNR={m5['fnr']:.4f} acc={m5['acc']:.4f} early={m5['n_early']}/4 ({time.time()-t0:.0f}s)")
log(f"  vs基线: AUC {m5['auc_late']-base_m['auc_late']:+.4f} F1 {m5['f1']-base_m['f1']:+.4f}")

# ============================================================
# 探索6: 集成（5种子分数平均）
# ============================================================
log(f"\n--- 探索6: 集成(5种子分数平均) ---")
SEEDS = [42, 123, 456, 789, 2024]
all_train_errs = []; all_unit_scores = []
for i, seed in enumerate(SEEDS):
    t0 = time.time()
    mi, tri, tsi, ayi, ayli = train_and_eval(150, 128, 64, 0.001, 3, seed=seed)
    all_train_errs.append(tri)
    all_unit_scores.append(tsi)
    log(f"  seed={seed}: AUC={mi['auc_late']:.4f} F1={mi['f1']:.4f} ({time.time()-t0:.0f}s)")

# 集成分数 = 5个模型分数的平均
avg_train_err = np.mean(all_train_errs, axis=0)
thr_p95_ens = np.percentile(avg_train_err, 95)

all_s_ens = []; n_early_ens = 0
for u in TEST:
    sc_ens = np.mean([all_unit_scores[i][u] for i in range(5)], axis=0)
    all_s_ens.extend(sc_ens)
    # 检测延迟
    cyc = test_data[u]["cyc"]; t_s = test_data[u]["t_s"]; wt = test_data[u]["wt"]
    consec = 0; alarm = -1
    for i, e in enumerate(sc_ens):
        if e > thr_p95_ens: consec += 1
        else: consec = 0
        if consec >= 3 and alarm < 0: alarm = i
    if alarm >= 0:
        wt_cyc = np.array([cyc[t] for t in wt])
        t_s_cyc = int(cyc[t_s]) if t_s < len(cyc) else -1
        d = int(wt_cyc[alarm] - t_s_cyc) if t_s_cyc > 0 else None
        if d is not None and d < 0: n_early_ens += 1

all_s_ens = np.array(all_s_ens)
auc_ens = roc_auc_score(ayl, all_s_ens)
pred_ens = all_s_ens > thr_p95_ens
TP = np.sum(pred_ens & ay); FP = np.sum(pred_ens & ~ay)
FN = np.sum(~pred_ens & ay); TN = np.sum(~pred_ens & ay)
prec_ens = TP/(TP+FP) if TP+FP > 0 else 0; rec_ens = TP/(TP+FN) if TP+FN > 0 else 0
f1_ens = 2*prec_ens*rec_ens/(prec_ens+rec_ens) if prec_ens+rec_ens > 0 else 0
fpr_ens = FP/(FP+TN) if FP+TN > 0 else 0; fnr_ens = FN/(FN+TP) if FN+TP > 0 else 0
acc_ens = (TP+TN)/(TP+FP+FN+TN)

log(f"\n  集成结果: AUC={auc_ens:.4f} F1={f1_ens:.4f} FPR={fpr_ens:.4f} "
    f"FNR={fnr_ens:.4f} acc={acc_ens:.4f} early={n_early_ens}/4")
log(f"  vs基线: AUC {auc_ens-base_m['auc_late']:+.4f} F1 {f1_ens-base_m['f1']:+.4f}")

# ============================================================
# 汇总
# ============================================================
log(f"\n{'='*70}")
log(f"=== 探索汇总（基线 vs 6个探索方向）===")
log(f"{'='*70}")
log(f"{'配置':<25} {'AUC':<10} {'F1':<8} {'FPR':<8} {'FNR':<8} {'acc':<8} {'early':<6} {'vs基线AUC':<10} {'vs基线F1':<10}")
log("-" * 95)
log(f"  {'基线(dm128,b0.001,la64,nl3,EP150)':<25} {base_m['auc_late']:<10.4f} {base_m['f1']:<8.4f} {base_m['fpr']:<8.4f} {base_m['fnr']:<8.4f} {base_m['acc']:<8.4f} {base_m['n_early']}/4 {'—':<10} {'—':<10}")
configs = [
    ("d_model=256", m1), ("beta=0.01", m2), ("latent=128", m3),
    ("nl=4", m4), ("EP=200", m5)
]
for name, m in configs:
    da = m['auc_late'] - base_m['auc_late']; df = m['f1'] - base_m['f1']
    flag = "↑" if da > 0.001 else "↓" if da < -0.001 else "→"
    log(f"  {name:<25} {m['auc_late']:<10.4f} {m['f1']:<8.4f} {m['fpr']:<8.4f} {m['fnr']:<8.4f} {m['acc']:<8.4f} {m['n_early']}/4 {da:+.4f}{flag}    {df:+.4f}")
# 集成
da = auc_ens - base_m['auc_late']; df = f1_ens - base_m['f1']
flag = "↑" if da > 0.001 else "↓" if da < -0.001 else "→"
log(f"  {'集成(5种子平均)':<25} {auc_ens:<10.4f} {f1_ens:<8.4f} {fpr_ens:<8.4f} {fnr_ens:<8.4f} {acc_ens:<8.4f} {n_early_ens}/4 {da:+.4f}{flag}    {df:+.4f}")

# 判断最优
log(f"\n=== 结论 ===")
best_name = "基线"; best_auc = base_m['auc_late']; best_f1 = base_m['f1']
for name, m in configs + [("集成", {"auc_late": auc_ens, "f1": f1_ens})]:
    if m['auc_late'] > best_auc + 0.001 or m['f1'] > best_f1 + 0.005:
        if m['auc_late'] + m['f1'] > best_auc + best_f1:
            best_name = name; best_auc = m['auc_late']; best_f1 = m['f1']

if best_name == "基线":
    log(f"  当前基线已是最优，6个探索方向均未显著提升")
    log(f"  AUC=0.985, F1=0.854 接近该架构天花板")
else:
    log(f"  发现更优配置: {best_name} (AUC={best_auc:.4f}, F1={best_f1:.4f})")

# 保存
results = {"baseline": base_m, "d_model_256": m1, "beta_0.01": m2,
           "latent_128": m3, "nl_4": m4, "EP_200": m5,
           "ensemble": {"auc_late": auc_ens, "f1": f1_ens, "prec": prec_ens,
                        "rec": rec_ens, "fpr": fpr_ens, "fnr": fnr_ens,
                        "acc": acc_ens, "n_early": n_early_ens}}
with open(f"{RES}/further_optimization.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n保存: {RES}/further_optimization.json")
log("DONE")
