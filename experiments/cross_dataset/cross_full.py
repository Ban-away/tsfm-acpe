# -*- coding: utf-8 -*-
"""完整跨数据集 + 迁移性验证。

实验矩阵：
1. 跨子集验证：N-CAPSS DS01（单工况）独立训练+测试
2. 跨数据集验证：C-MAPSS FD001/FD004（已就绪脚本）
3. 迁移性测试：DS02训练→DS01测试，DS02训练→FD001测试
4. 跨工况迁移：FD001训练→FD004测试

用 iTrans-VAE+FiLM（快速），验证 VAE+FiLM 改进的跨数据集泛化性。
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
import h5py
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/cross_full.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

W = 90; STRIDE = 60; EPOCHS = 50; BS = 64; LATENT = 64; BETA = 0.001; WD = 0.1
RESULTS_DIR = "/root/autodl-tmp/pilot/repo/runs/full_validation"
os.makedirs(RESULTS_DIR, exist_ok=True)

from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

# === N-CMAPSS 数据加载 ===
def load_ncmapss(ds_path, train_units, test_units, healthy_cyc=3):
    """加载 N-CMAPSS 任意子集。"""
    with h5py.File(ds_path, "r") as f:
        # 确定机组在哪个 split
        all_units = []
        for sp in ("dev", "test"):
            units = sorted(set(np.unique(f[f"A_{sp}"][:, 0]).astype(int).tolist()))
            all_units.extend([(u, sp) for u in units])
    
    # 加载数据
    unit_data = {}
    with h5py.File(ds_path, "r") as f:
        for u, sp in all_units:
            if u not in train_units and u not in test_units:
                continue
            A = f[f"A_{sp}"][:]; X = f[f"X_s_{sp}"][:]; Wm = f[f"W_{sp}"][:]
            m = A[:, 0] == u
            cyc = A[m, 1].astype(int)
            hs = A[m, 3].astype(float)
            unit_data[u] = {
                "X": X[m].astype(np.float32), "W": Wm[m].astype(np.float32),
                "cyc": cyc, "hs": hs,
                "first_row": int(np.argmax(m)), "n_rows": int(m.sum())
            }
    
    # 通道数和工况数
    if unit_data:
        N_CH = next(iter(unit_data.values()))["X"].shape[1]
        N_W = next(iter(unit_data.values()))["W"].shape[1]
    else:
        return None, None, None, None, None, None, None, None, None
    
    # 计算 t_s（hs 翻转）
    import pandas as pd
    for u in unit_data:
        hs = unit_data[u]["hs"]
        cyc = unit_data[u]["cyc"]
        hs_c = pd.Series(hs).groupby(cyc).mean()
        t_s = int(np.argmax(hs_c.values < 0.999)) if (hs_c.values < 0.999).any() else len(cyc)
        unit_data[u]["t_s"] = t_s
    
    # 收集训练数据（健康段）
    all_train_X = []; train_tensors = []
    for u in train_units:
        if u not in unit_data: continue
        ud = unit_data[u]
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        all_train_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        for t in wt:
            if t+1 < len(cyc) and cyc[t+1] < healthy_cyc:
                train_tensors.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))
    
    # 归一化
    all_X = np.concatenate(all_train_X, axis=0)
    mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
    all_W_list = [unit_data[u]["W"] for u in train_units if u in unit_data]
    all_W_arr = np.concatenate(all_W_list, axis=0)
    mu_w = all_W_arr.mean(axis=0); sigma_w = all_W_arr.std(axis=0) + 1e-6
    
    # 归一化训练 tensor
    norm_tensors = []
    for x_w, w_w in train_tensors:
        xn = (x_w - mu_x) / sigma_x; wn = (w_w - mu_w) / sigma_w
        norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    
    return norm_tensors, unit_data, mu_x, sigma_x, mu_w, sigma_w, N_CH, N_W, train_tensors

def eval_ncmapss(model, unit_data, test_units, mu_x, sigma_x, mu_w, sigma_w, use_film, N_S):
    """在 N-CAPSS 数据上评测模型。"""
    model.eval()
    results = {}; late_max_l = []; full_max_l = []
    
    for u in test_units:
        if u not in unit_data: continue
        ud = unit_data[u]
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        t_s = ud["t_s"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        
        all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            with torch.no_grad():
                x_hat, _, _ = model(ctxs, conds)
                sq = (ctxs - x_hat)**2
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_max = np.concatenate(all_max)[:len(wt)]
        
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= t_s
        y_l = wt_cyc >= t_s + 0.5 * (cyc.max() - t_s)
        def sa(yv, sv): return roc_auc_score(yv, sv) if len(np.unique(yv))>1 else float("nan")
        r = {"late_max": sa(y_l, all_max), "full_max": sa(y, all_max)}
        results[u] = r
        if not np.isnan(r["late_max"]): late_max_l.append(r["late_max"])
        if not np.isnan(r["full_max"]): full_max_l.append(r["full_max"])
    
    summary = {"late_max": np.mean(late_max_l) if late_max_l else 0, "full_max": np.mean(full_max_l) if full_max_l else 0}
    return results, summary

# === C-MAPSS 数据加载 ===
def load_cmapss(fd, max_train=80, max_test=20):
    import pandas as pd
    data_dir = "/root/autodl-tmp/pilot/data/C-MAPSS"
    names = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train_df = pd.read_csv(os.path.join(data_dir, f"train_{fd}.txt"), sep=r"\s+", header=None, names=names)
    
    EXCLUDE = {"s1","s5","s6","s10","s16","s18","s19"}
    KEEP = [f"s{i}" for i in range(1,22) if f"s{i}" not in EXCLUDE]
    OP = ["op1", "op2", "op3"]
    
    all_units = sorted(train_df["unit"].unique())
    train_units = all_units[:max_train]
    test_units = all_units[max_train:max_train+max_test]
    
    def get_onset(u):
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        n = len(udf)
        rul = n - np.arange(n)
        return int(np.argmax(rul < 125)) if (rul < 125).any() else n
    
    all_train_X = []; train_tensors = []
    for u in train_units:
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32); Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int); onset = get_onset(u)
        all_train_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        for t in wt:
            if t < onset:
                train_tensors.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))
    
    all_X = np.concatenate(all_train_X, axis=0)
    mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
    all_W = np.concatenate([train_df[train_df["unit"]==u][OP].to_numpy(np.float32) for u in train_units], axis=0)
    mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6
    
    norm_tensors = []
    for x_w, w_w in train_tensors:
        xn = (x_w - mu_x)/sigma_x; wn = (w_w - mu_w)/sigma_w
        norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    
    test_data = {}
    for u in test_units:
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        test_data[u] = {"X": udf[KEEP].to_numpy(np.float32), "W": udf[OP].to_numpy(np.float32),
                         "cyc": udf["cycle"].to_numpy(int), "onset": get_onset(u)}
    
    return norm_tensors, test_data, mu_x, sigma_x, mu_w, sigma_w, len(KEEP), len(OP)

def eval_cmapss(model, test_data, mu_x, sigma_x, mu_w, sigma_w, use_film):
    model.eval()
    late_max_l = []; full_max_l = []; results = {}
    for u, td in test_data.items():
        X, Wm, cyc, onset = td["X"], td["W"], td["cyc"], td["onset"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            with torch.no_grad():
                x_hat, _, _ = model(ctxs, conds)
                sq = (ctxs - x_hat)**2
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_max = np.concatenate(all_max)[:len(wt)]
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= onset; y_l = wt_cyc >= onset + 0.5*(cyc.max()-onset)
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r = {"late_max": sa(y_l, all_max), "full_max": sa(y, all_max)}
        results[u] = r
        if not np.isnan(r["late_max"]): late_max_l.append(r["late_max"])
        if not np.isnan(r["full_max"]): full_max_l.append(r["full_max"])
    return results, {"late_max": np.mean(late_max_l) if late_max_l else 0, "full_max": np.mean(full_max_l) if full_max_l else 0}

# === 模型 ===
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, d_model=128, nhead=4, num_layers=3, latent=64, cond_dim=4, drop=0.1, use_film=True):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model; self.use_film = use_film
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent); self.to_logvar = nn.Linear(enc_dim, latent)
        if use_film: self.film = nn.Linear(cond_dim, latent * 2)
        self.from_latent = nn.Linear(latent, enc_dim); self.recon = nn.Linear(d_model, win)
    def forward(self, x, cond=None):
        B = x.shape[0]
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        h_flat = h.reshape(B, -1)
        mu = self.to_mu(h_flat); logvar = self.to_logvar(h_flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        if self.use_film and cond is not None:
            gp = self.film(cond); gamma, beta = gp.chunk(2, dim=-1)
            z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h_dec), mu, logvar

def train_model(train_tensors, n_ch, cond_dim, use_film, seed=42):
    set_seed(seed)
    model = iTransVAEFiLM(n_ch, W, 128, 4, 3, LATENT, cond_dim, 0.1, use_film).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_tensors))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            bx = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            bw = torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            x_hat, mu_z, logvar = model(bx, bw)
            recon = nn.functional.mse_loss(x_hat, bx, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar - mu_z**2 - logvar.exp()).sum(dim=1).mean()
            loss = recon + BETA * kl
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep+1) % 25 == 0:
            log(f"    Ep {ep+1}: loss={loss.item():.4f}")
    return model

# === 执行 ===
log("=== 完整跨数据集 + 迁移性验证 ===")

all_results = {}

# 1. N-CAPSS DS01 跨子集验证
log("\n--- 1. N-CAPSS DS01 跨子集验证 ---")
try:
    ds01_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
    # DS01 的机组列表
    with h5py.File(ds01_path, "r") as f:
        dev_units = sorted(set(np.unique(f["A_dev"][:, 0]).astype(int).tolist()))
        test_units_ds01 = sorted(set(np.unique(f["A_test"][:, 0]).astype(int).tolist()))
    log(f"  DS01: dev={dev_units[:6]}... test={test_units_ds01}")
    
    train_u = dev_units[:5] if len(dev_units) >= 5 else dev_units
    test_u = test_units_ds01[:4] if len(test_units_ds01) >= 4 else test_units_ds01
    
    tr, ud, mx, sx, mw, sw, nch, nw, _ = load_ncmapss(ds01_path, train_u, train_u + test_u)
    model = train_model(tr, nch, nw, use_film=True, seed=42)
    r, s = eval_ncmapss(model, ud, test_u, mx, sx, mw, sw, True, nch)
    log(f"  DS01: late_max={s['late_max']:.4f} full_max={s['full_max']:.4f}")
    all_results["ncmapss_ds01"] = {"summary": s, "train_units": train_u, "test_units": test_u}
    with open(os.path.join(RESULTS_DIR, "cross_ncmapss_ds01.json"), "w") as f:
        json.dump({"results": {"per_unit": r, "summary": s}, "config": {"dataset": "DS01", "train": train_u, "test": test_u}}, f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ DS01 失败: {e}"); import traceback; traceback.print_exc()

# 2. C-MAPSS FD001 跨数据集验证
log("\n--- 2. C-MAPSS FD001 跨数据集验证 ---")
try:
    tr, td, mx, sx, mw, sw, nch, nw = load_cmapss("FD001")
    model = train_model(tr, nch, nw, use_film=False, seed=42)  # FD001 单工况，无FiLM
    r, s = eval_cmapss(model, td, mx, sx, mw, sw, False)
    log(f"  FD001: late_max={s['late_max']:.4f} full_max={s['full_max']:.4f}")
    all_results["cmapss_fd001"] = {"summary": s}
    with open(os.path.join(RESULTS_DIR, "cross_cmapss_fd001.json"), "w") as f:
        json.dump({"results": {"per_unit": r, "summary": s}}, f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ FD001 失败: {e}")

# 3. C-MAPSS FD004 跨数据集验证
log("\n--- 3. C-MAPSS FD004 跨数据集验证 ---")
try:
    tr, td, mx, sx, mw, sw, nch, nw = load_cmapss("FD004", max_train=150, max_test=30)
    model = train_model(tr, nch, nw, use_film=True, seed=42)  # FD004 多工况，用FiLM
    r, s = eval_cmapss(model, td, mx, sx, mw, sw, True)
    log(f"  FD004: late_max={s['late_max']:.4f} full_max={s['full_max']:.4f}")
    all_results["cmapss_fd004"] = {"summary": s}
    with open(os.path.join(RESULTS_DIR, "cross_cmapss_fd004.json"), "w") as f:
        json.dump({"results": {"per_unit": r, "summary": s}}, f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ FD004 失败: {e}")

# 4. 迁移性测试：DS02 训练 → DS01 测试
log("\n--- 4. 迁移测试: DS02→DS01 ---")
try:
    ds02_path = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
    ds01_path = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS01-005.h5"
    
    # DS02 训练
    tr_ds02, ud_ds02, mx2, sx2, mw2, sw2, nch2, nw2, _ = load_ncmapss(ds02_path, [2,5,10,16,18], [11,14,15])
    model = train_model(tr_ds02, nch2, nw2, use_film=True, seed=42)
    
    # DS02 评测（参考）
    r_ds02, s_ds02 = eval_ncmapss(model, ud_ds02, [11,14,15], mx2, sx2, mw2, sw2, True, nch2)
    log(f"  DS02(源): late_max={s_ds02['late_max']:.4f}")
    
    # DS01 评测（迁移，用 DS02 归一化统计）
    with h5py.File(ds01_path, "r") as f:
        test_units_ds01 = sorted(set(np.unique(f["A_test"][:, 0]).astype(int).tolist()))[:4]
    _, ud_ds01, _, _, _, _, nch1, nw1, _ = load_ncmapss(ds01_path, [], test_units_ds01)
    
    # 检查通道数一致
    if nch1 == nch2:
        r_ds01, s_ds01 = eval_ncmapss(model, ud_ds01, test_units_ds01, mx2, sx2, mw2, sw2, True, nch2)
        log(f"  DS01(迁移): late_max={s_ds01['late_max']:.4f} full_max={s_ds01['full_max']:.4f}")
        all_results["transfer_ds02_to_ds01"] = {"source": "DS02", "target": "DS01", "source_result": s_ds02, "target_result": s_ds01}
    else:
        log(f"  通道数不匹配: DS02={nch2} DS01={nch1}，跳过")
    
    with open(os.path.join(RESULTS_DIR, "transfer_ds02_ds01.json"), "w") as f:
        json.dump(all_results.get("transfer_ds02_to_ds01", {}), f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ 迁移DS02→DS01 失败: {e}"); import traceback; traceback.print_exc()

# 5. 迁移性测试：FD001 训练 → FD004 测试（跨工况迁移）
log("\n--- 5. 迁移测试: FD001→FD004 ---")
try:
    tr_fd001, td_fd001, mx_f1, sx_f1, mw_f1, sw_f1, nch_f1, nw_f1 = load_cmapss("FD001")
    model = train_model(tr_fd001, nch_f1, nw_f1, use_film=False, seed=42)
    r1, s1 = eval_cmapss(model, td_fd001, mx_f1, sx_f1, mw_f1, sw_f1, False)
    log(f"  FD001(源): late_max={s1['late_max']:.4f}")
    
    # FD004 评测（迁移，用 FD001 归一化统计）
    _, td_fd004, _, _, _, _, nch_f4, nw_f4 = load_cmapss("FD004", max_train=10, max_test=20)
    if nch_f4 == nch_f1:
        r4, s4 = eval_cmapss(model, td_fd004, mx_f1, sx_f1, mw_f1, sw_f1, False)
        log(f"  FD004(迁移): late_max={s4['late_max']:.4f} full_max={s4['full_max']:.4f}")
        all_results["transfer_fd001_to_fd004"] = {"source": "FD001", "target": "FD004", "source_result": s1, "target_result": s4}
    
    with open(os.path.join(RESULTS_DIR, "transfer_fd001_fd004.json"), "w") as f:
        json.dump(all_results.get("transfer_fd001_to_fd004", {}), f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ 迁移FD001→FD004 失败: {e}")

# 汇总
log(f"\n=== 跨数据集+迁移性验证汇总 ===")
log(f"{'实验':<30} {'late_max':<12} {'full_max':<12}")
log("-" * 54)
log(f"  {'N-CAPSS DS02(参考)':<28} 0.958        0.835")
for k, v in all_results.items():
    s = v.get("summary") or v.get("target_result", {})
    if s:
        log(f"  {k:<28} {s.get('late_max',0):<12.4f} {s.get('full_max',0):<12.4f}")

with open(os.path.join(RESULTS_DIR, "CROSS_DATASET_SUMMARY.json"), "w") as f:
    json.dump(all_results, f, indent=2, default=str)
log("DONE")
