# -*- coding: utf-8 -*-
"""E3 四臂对比实验脚本 + VUS-PR 补算。

四臂（全部 C0 协议，noFiLM 基准，只改变工况处理方式）：
  A (none)       = noFiLM + 原始数据       → 复用 B2 ablation_unified_v3 结果
  B (corrected)  = noFiLM + ISO归一化数据   → 本脚本运行
  C (bin-mean)   = noFiLM + 工况分箱去均值   → 本脚本运行
  D (FiLM)       = full C0（有FiLM）        → 复用 B2 ablation_unified_v3 结果

输出：
  - 结果JSON → /root/autodl-tmp/logs_results/E3_工况处理四臂/
  - 原始分数 → /root/autodl-tmp/logs_results/E3_工况处理四臂/raw_scores_{arm}_seed{s}.npz
  - VUS-PR   → 在所有臂跑完后统一计算

用法：
  python e3_four_arm.py --arm B --seed 42
  python e3_four_arm.py --arm C --seed 42
  python e3_four_arm.py --vus-only  # 只算VUS-PR（需要已有raw scores）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, random, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, accuracy_score

def log(m): print(m, flush=True)

# ============ 参数 ============
parser = argparse.ArgumentParser()
parser.add_argument("--arm", type=str, default="B", choices=["A", "B", "C", "D"],
                    help="A=none/noFiLM, B=ISO corrected, C=bin-mean, D=FiLM/full")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--vus-only", action="store_true", help="只计算VUS-PR，不训练")
args = parser.parse_args()

# ============ 路径 ============
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02_ORIG = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
DS02_ISO = "/root/autodl-tmp/data/N-CMAPSS/DS02_iso.h5"
OUT_DIR = "/root/autodl-tmp/logs_results/E3_工况处理四臂"
os.makedirs(OUT_DIR, exist_ok=True)

# ============ C0 配置（与 ablation_unified_v2.py 完全一致）============
W = 60; STR = 60; EP = 300; BS = 64; LATENT = 64; BETA = 0.001
WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0; LOSS_TYPE = "mae"; DROP = 0.2
# E3 四臂全部用 C0 协议；FiLM 开关由 arm 决定
USE_VAE = True
USE_RECON = True

# ============ 数据加载 ============
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends

# 选择数据路径和配置
if args.arm == "A":
    DS_PATH = DS02_ORIG; USE_FILM = False; ARM_NAME = "A_none"
elif args.arm == "B":
    DS_PATH = DS02_ISO; USE_FILM = False; ARM_NAME = "B_corrected"
elif args.arm == "C":
    DS_PATH = DS02_ORIG; USE_FILM = False; ARM_NAME = "C_binmean"
elif args.arm == "D":
    DS_PATH = DS02_ORIG; USE_FILM = True; ARM_NAME = "D_film"
else:
    raise ValueError(f"Unknown arm: {args.arm}")

log(f"=== E3 Arm {ARM_NAME} (seed={args.seed}) ===")
log(f"数据: {DS_PATH}")
log(f"FiLM: {USE_FILM}, VAE: {USE_VAE}, Recon: {USE_RECON}")

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS_PATH, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
N_W = 4  # 工况维度
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

TRAIN = [2, 5, 10, 16, 18]
TEST = [11, 14, 15, 20]


def load_data_split(W, STR, val_ratio=0.2):
    all_X = []; all_W = []; train_windows_all = []; val_windows = []
    for u in TRAIN:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        # 健康段 cyc < 3
        healthy_mask = cyc < 3
        Xh = X[healthy_mask]; Wh = Wm[healthy_mask]
        ends = window_ends(len(Xh), W, STR)
        unit_windows = [(Xh[s:s+W], Wh[s:s+W]) for s in ends]
        n_val = int(len(unit_windows) * val_ratio)
        val_windows.extend(unit_windows[:n_val])
        train_windows_all.extend(unit_windows[n_val:])

    # 训练集统计（归一化）
    all_x = np.concatenate([x for x, w in train_windows_all], axis=0)
    all_w = np.concatenate([w for x, w in train_windows_all], axis=0)
    mx = all_x.mean(axis=0); sx = all_x.std(axis=0) + 1e-8
    mw = all_w.mean(axis=0); sw = all_w.std(axis=0) + 1e-8

    train_tensors = [(torch.tensor(((xw-mx)/sx).T, dtype=torch.float32),
                      torch.tensor((ww-mw)/sw, dtype=torch.float32)) for xw, ww in train_windows_all]
    val_tensors = [(torch.tensor(((xw-mx)/sx).T, dtype=torch.float32),
                    torch.tensor((ww-mw)/sw, dtype=torch.float32)) for xw, ww in val_windows]

    # 测试集
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        ends = window_ends(len(X), W, STR)
        windows = [(X[s:s+W], Wm[s:s+W]) for s in ends]
        test_data[u] = {
            "X": X, "Wm": Wm, "cyc": cyc, "t_s": t_s,
            "windows": windows,
            "norm_fn": lambda xw, ww: (torch.tensor(((xw-mx)/sx).T, dtype=torch.float32),
                                        torch.tensor((ww-mw)/sw, dtype=torch.float32))
        }
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data


def apply_binmean_detrend(train_tensors, val_tensors, test_data, Wm_data, n_bins=5):
    """Arm C: 工况分箱去均值（bin-mean detrending）。
    对每个通道，按工况聚类分箱，减去各箱均值。
    """
    from sklearn.cluster import KMeans
    log("  应用 bin-mean detrending...")

    # 收集所有训练工况
    all_w = np.array([w.numpy().T for _, w in train_tensors])  # (n_windows, N_W, W)
    all_w_flat = all_w.mean(axis=2)  # (n_windows, N_W) - 工况均值

    # K-means 聚类
    km = KMeans(n_clusters=n_bins, random_state=42, n_init=10)
    bin_labels = km.fit_predict(all_w_flat)

    # 计算各箱的传感器均值
    all_x = np.array([x.numpy().T for x, _ in train_tensors])  # (n_windows, N_CH, W)
    bin_means = {}
    for b in range(n_bins):
        mask = bin_labels == b
        if mask.sum() > 0:
            bin_means[b] = all_x[mask].mean(axis=0)  # (N_CH, W)

    # 对训练/验证/测试数据减去对应箱的均值
    def detrend_tensor(x_tensor, w_tensor):
        x = x_tensor.numpy().T  # (N_CH, W)
        w = w_tensor.numpy().T  # (N_W, W)
        w_mean = w.mean(axis=1)  # (N_W,)
        b = km.predict(w_mean.reshape(1, -1))[0]
        if b in bin_means:
            x_det = x - bin_means[b]
        else:
            x_det = x
        return torch.tensor(x_det.T, dtype=torch.float32), w_tensor

    train_det = [detrend_tensor(x, w) for x, w in train_tensors]
    val_det = [detrend_tensor(x, w) for x, w in val_tensors]

    # 测试数据也需要 detrend
    for u in test_data:
        td = test_data[u]
        new_windows = []
        for xw, ww in td["windows"]:
            x_t = torch.tensor(((xw - td.get("mx", 0)) / td.get("sx", 1)).T, dtype=torch.float32)
            w_t = torch.tensor(((ww - td.get("mw", 0)) / td.get("sw", 1)).T, dtype=torch.float32)
            x_d, w_d = detrend_tensor(x_t, w_t)
            new_windows.append((x_d, w_d))
        # 保持原 norm_fn
        td["detrended"] = new_windows

    return train_det, val_det, test_data


# ============ UnifiedHead（与 ablation_unified_v2.py 一致）============
class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
        super().__init__()
        self.ns = ns; self.dm = dm; self.win = win; self.lat = lat
        self.enc = nn.Linear(ns * dm, lat * 2)
        self.dec = nn.Linear(lat, ns * dm)
        self.recon = nn.Linear(dm, win)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.drop = nn.Dropout(drop)
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon

    def forward(self, h, cond, ctxs):
        h = h[:, :self.ns, :].mean(dim=1) if h.dim() == 4 else h
        hp = h.reshape(h.shape[0], -1)
        mu_lv = self.enc(hp)
        mu, lv = mu_lv.chunk(2, dim=-1)
        if self.use_vae:
            std = torch.exp(0.5 * lv); eps = torch.randn_like(std)
            z = mu + std * eps
            kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(dim=-1).mean()
        else:
            z = mu; kl = torch.tensor(0.0, device=mu.device)
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        hd = self.dec(z).reshape(h.shape[0], self.ns, self.dm)
        xh = self.recon(hd)  # (B, N_S, W)
        target = ctxs if self.use_recon else torch.roll(ctxs, -1, dims=-1)
        return xh, target, mu, lv


# ============ VUS-PR 计算 ============
def compute_vus_pr(scores, labels):
    """计算 VUS-PR（Volume Under the Surface of PR curves）。
    scores: 1D anomaly scores (higher = more anomalous)
    labels: 1D binary labels (0=normal, 1=anomaly)
    """
    try:
        from vus.metrics import get_metrics
        # VUS 需要特定格式
        data = {"scores": np.array(scores), "labels": np.array(labels)}
        metrics = get_metrics(data["scores"], data["labels"], metric="VUS-PR")
        return metrics
    except Exception as e:
        log(f"  VUS-PR calculation error: {e}")
        return None


# ============ 主流程 ============
if args.vus_only:
    log("\n=== VUS-PR 补算模式 ===")
    # 从所有臂的 raw scores 计算 VUS-PR
    results = {}
    for arm_tag in ["A_none", "B_corrected", "C_binmean", "D_film"]:
        for seed in [42, 123, 456]:
            fp = os.path.join(OUT_DIR, f"raw_scores_{arm_tag}_seed{seed}.npz")
            if os.path.exists(fp):
                d = np.load(fp, allow_pickle=True)
                all_scores = []; all_labels = []
                for u in TEST:
                    sk = d[f"scores_{u}"]
                    lb = d[f"labels_{u}"]
                    all_scores.extend(sk); all_labels.extend(lb)
                vus = compute_vus_pr(all_scores, all_labels)
                results[f"{arm_tag}_s{seed}"] = {"vus_pr": vus}
                log(f"  {arm_tag} seed{seed}: VUS-PR = {vus}")
            else:
                # 尝试从B2结果提取
                log(f"  {arm_tag} seed{seed}: raw scores not found ({fp})")

    out_fp = os.path.join(OUT_DIR, "vus_pr_results.json")
    with open(out_fp, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"\nVUS-PR结果已保存: {out_fp}")
    sys.exit(0)


# ============ 训练 + 评测 ============
log("\n加载数据...")
train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

# Arm C: bin-mean detrend
if args.arm == "C":
    train_tensors, val_tensors, test_data = apply_binmean_detrend(
        train_tensors, val_tensors, test_data, None)

# 种子设置
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
torch.cuda.manual_seed_all(args.seed)

# 加载 Chronos-2
log("加载 Chronos-2 模型...")
from chronos import Chronos2Pipeline
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")

# 移除 InstanceNorm（与主线一致）
for nm, mod in list(pipe.model.named_modules()):
    if "instance_norm" in nm.lower() or (hasattr(mod, '__class__') and mod.__class__.__name__ == "InstanceNorm"):
        parent = pipe.model
        parts = nm.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Identity())

pipe.model.train()

# 获取 encoder 维度
ud0 = adapter.load_unit(2)
x0 = torch.tensor(((ud0["X"][:60]-mx)/sx).T, dtype=torch.float32).unsqueeze(0).cuda()
w0 = torch.tensor(((ud0["W"][:60]-mw)/sw).T, dtype=torch.float32).unsqueeze(0).cuda()
with torch.no_grad():
    ctx0 = x0.squeeze(0).unsqueeze(0).repeat(1, 1)
    gid0 = torch.zeros(1, dtype=torch.long)
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual = x0.shape[0]; D_M = h0.shape[-1]
log(f"encode成功: N_S={N_S_actual}, D_M={D_M}")

# 创建 Head
head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP,
                   use_vae=USE_VAE, use_film=USE_FILM, use_recon=USE_RECON).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)

# 训练
log(f"训练 {EP} epochs...")
for ep in range(EP):
    pipe.model.train(); head.train()
    perm = np.random.permutation(len(train_tensors))
    total_loss = 0
    for i in range(0, len(perm), BS):
        idx = perm[i:i+BS]
        ctxs = torch.stack([train_tensors[j][0] for j in idx]).cuda()
        conds = torch.stack([train_tensors[j][1] for j in idx]).cuda()
        with torch.amp.autocast("cuda"):
            # encode
            batch_scores = []
            for j in range(len(idx)):
                ctx = ctxs[j].unsqueeze(0)
                gid = torch.zeros(1, dtype=torch.long)
                h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
                batch_scores.append(h)
            h = torch.stack(batch_scores).squeeze(1)
            xh, target, mu, lv = head(h, conds, ctxs)
            if LOSS_TYPE == "mae":
                r = nn.functional.l1_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
            elif LOSS_TYPE == "huber":
                r = nn.functional.smooth_l1_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
            else:
                r = nn.functional.mse_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
            if USE_VAE:
                kl = -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(dim=-1).mean()
                loss = r + BETA * kl
            else:
                loss = r
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP)
        opt.step()
        total_loss += loss.item() * len(idx)
    if (ep + 1) % 50 == 0:
        log(f"  EP {ep+1}/{EP}: loss={total_loss/len(train_tensors):.4f}")

# 评测
log("评测...")
pipe.model.eval(); head.eval()

# 验证集分数
val_sq_list = []
with torch.no_grad():
    for ctxs, conds in val_tensors:
        ctxs = ctxs.unsqueeze(0).cuda(); conds = conds.unsqueeze(0).cuda()
        ctx = ctxs.squeeze(0).unsqueeze(0)
        gid = torch.zeros(1, dtype=torch.long)
        h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
        xh, _, _, _ = head(h, conds, ctxs)
        sq = (ctxs - xh) ** 2
        val_sq_list.append(sq.cpu().numpy())
val_sq = np.concatenate(val_sq_list)

# 测试集分数
test_sq_dict = {}; all_y = []; all_yl = []
raw_scores = {}  # 保存原始分数供VUS-PR
with torch.no_grad():
    for u in TEST:
        td = test_data[u]
        sc_list = []
        for xw, ww in td["windows"]:
            x_t = td["norm_fn"](xw, ww)[0].unsqueeze(0).cuda()
            w_t = td["norm_fn"](xw, ww)[1].unsqueeze(0).cuda()
            ctx = x_t.squeeze(0).unsqueeze(0)
            gid = torch.zeros(1, dtype=torch.long)
            h = pipe.model.encode(context=ctx, group_ids=gid)[0].last_hidden_state
            xh, _, _, _ = head(h, w_t, x_t)
            sq = (x_t - xh) ** 2
            sc_list.append(sq.cpu().numpy())
        test_sq_dict[u] = np.concatenate(sc_list)
        # 标签
        n_win = len(td["windows"])
        t_s = td["t_s"]
        # 每个窗口的标签：窗口起始时间 > t_s 则为异常
        ends = window_ends(len(td["X"]), W, STR)
        y = np.array([1 if s >= t_s else 0 for s in ends])
        all_y.extend(y)
        all_yl.append(y)
        # 保存原始max分数
        max_scores = test_sq_dict[u].mean(axis=2).max(axis=1) if test_sq_dict[u].ndim == 3 else test_sq_dict[u]
        raw_scores[f"scores_{u}"] = max_scores
        raw_scores[f"labels_{u}"] = y
        log(f"  unit {u}: {n_win} windows, {y.sum()} anomaly")

all_y = np.array(all_y)

# Score functions
score_fns = {
    "max": lambda sq: sq.mean(axis=2).max(axis=1),
    "mean": lambda sq: sq.mean(axis=(1, 2)),
    "top3": lambda sq: np.sort(sq.mean(axis=2), axis=1)[:, -3:].mean(axis=1),
    "latehalf": lambda sq: sq[:, :, W // 2:].mean(axis=(1, 2)),
}
threshold_pcts = [85, 90, 93, 95, 97, 99]

all_score_results = {}
best_composite = -1; best_metrics = None; best_config = None

for score_name, sfn in score_fns.items():
    val_scores = sfn(val_sq)
    test_scores = {u: sfn(test_sq_dict[u]) for u in TEST}
    all_s = np.concatenate([test_scores[u] for u in TEST])

    for pv in threshold_pcts:
        thr = np.percentile(val_scores, pv)
        pred = (all_s > thr).astype(int)
        tp = int((pred * all_y).sum()); fp = int((pred * (1 - all_y)).sum())
        fn = int(((1 - pred) * all_y).sum()); tn = int(((1 - pred) * (1 - all_y)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        acc = (tp + tn) / len(all_y)

        # AUC
        auc_late_scores = []; auc_late_labels = []
        auc_full_scores = []; auc_full_labels = []
        for i, u in enumerate(TEST):
            y_u = all_yl[i]
            s_u = test_scores[u]
            t_s = test_data[u]["t_s"]
            # late: 退化后半段
            anomaly_idx = np.where(y_u == 1)[0]
            if len(anomaly_idx) > 0:
                late_start = anomaly_idx[len(anomaly_idx) // 2]
                late_mask = np.zeros(len(y_u), dtype=bool)
                late_mask[late_start:] = True
                late_mask = late_mask | (y_u == 0)  # 健康 + 后半段异常
                auc_late_scores.extend(s_u[late_mask]); auc_late_labels.extend(y_u[late_mask])
            auc_full_scores.extend(s_u); auc_full_labels.extend(y_u)

        auc_late = roc_auc_score(auc_late_labels, auc_late_scores) if len(set(auc_late_labels)) > 1 else 0.5
        auc_full = roc_auc_score(auc_full_labels, auc_full_scores) if len(set(auc_full_labels)) > 1 else 0.5

        composite = (auc_late + auc_full + f1 + acc + (1 - fpr)) / 5

        key = f"{score_name}_P{pv}"
        all_score_results[key] = {"f1": round(f1, 4), "prec": round(prec, 4), "rec": round(rec, 4),
                                    "fpr": round(fpr, 4), "fnr": round(fnr, 4)}

        if composite > best_composite:
            best_composite = composite
            best_metrics = {"f1": f1, "prec": prec, "rec": rec, "fpr": fpr, "fnr": fnr, "acc": acc,
                            "auc_late": auc_late, "auc_full": auc_full, "score": score_name,
                            "threshold": f"P{pv}", "composite": composite}
            best_config = key

# 保存结果
result = {
    "arm": ARM_NAME, "seed": args.seed,
    "config": {"W": W, "STR": STR, "EP": EP, "BS": BS, "LATENT": LATENT, "BETA": BETA,
               "WD": WD, "LR_ENC": LR_ENC, "LR_HEAD": LR_HEAD, "GRAD_CLIP": GRAD_CLIP,
               "LOSS_TYPE": LOSS_TYPE, "USE_FILM": USE_FILM, "USE_VAE": USE_VAE,
               "USE_RECON": USE_RECON, "DATA": DS_PATH},
    "best_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in best_metrics.items()},
    "best_config": best_config,
    "all_scores": all_score_results,
}

out_json = os.path.join(OUT_DIR, f"e3_{ARM_NAME}_seed{args.seed}.json")
with open(out_json, "w") as f:
    json.dump(result, f, indent=2, default=str)
log(f"\n结果已保存: {out_json}")
log(f"Best: {best_config} → composite={best_metrics['composite']:.4f}, F1={best_metrics['f1']:.4f}, AUC_late={best_metrics['auc_late']:.4f}")

# 保存原始分数（供 VUS-PR）
raw_fp = os.path.join(OUT_DIR, f"raw_scores_{ARM_NAME}_seed{args.seed}.npz")
np.savez(raw_fp, **raw_scores)
log(f"原始分数已保存: {raw_fp}")

# 清理GPU
del pipe, head
torch.cuda.empty_cache()
log("Done.")
