# -*- coding: utf-8 -*-
"""PHM 修复版：修复 onset 计算 + 索引问题。

PHM2025: Cycles_to_WW 值很大(910-8510)，改用 Cumulative_WWs>0 作为 onset
PHM2024: 检查数据行数，防止索引越界
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/phm_fixed.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

W = 90; STRIDE = 60; EPOCHS = 30; BS = 64; LATENT = 64; BETA = 0.001
RESULTS_DIR = "/root/autodl-tmp/code/runs/full_validation"

from tsfm_acpe.data.windowing import window_ends

class iTransVAE(nn.Module):
    def __init__(self, n_ch, win, d_model=128, nhead=4, num_layers=3, latent=64, drop=0.1, use_film=False, cond_dim=0):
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

def train_model(train_tensors, n_ch, use_film=False, cond_dim=0, seed=42):
    set_seed(seed)
    model = iTransVAE(n_ch, W, 128, 4, 3, LATENT, 0.1, use_film, cond_dim).cuda()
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
        if (ep+1) % 10 == 0:
            log(f"    Ep {ep+1}: loss={loss.item():.4f}")
    return model

# === PHM2025 修复版 ===
log("=== PHM2025 多机型验证（修复版）===")
try:
    df = pd.read_csv("/root/autodl-tmp/data/PHM/training_data.csv")
    sensors = ["Sensed_Pamb","Sensed_Pt2","Sensed_TAT","Sensed_WFuel","Sensed_VAFN","Sensed_VBV",
               "Sensed_Fan_Speed","Sensed_Core_Speed","Sensed_T25","Sensed_T3","Sensed_Ps3",
               "Sensed_T45","Sensed_P25","Sensed_T5"]
    cond_cols = ["Sensed_Altitude", "Sensed_Mach"]
    
    esns = sorted(df["ESN"].unique())
    log(f"  机型: {esns}, 传感器: {len(sensors)}")
    
    # 检查退化指标分布
    for col in ["Cycles_to_WW", "Cumulative_WWs"]:
        if col in df.columns:
            log(f"  {col}: min={df[col].min()}, max={df[col].max()}, median={df[col].median()}")
    
    unit_data = {}
    for esn in esns:
        edf = df[df["ESN"]==esn].sort_values("Cycles_Since_New")
        X = edf[sensors].to_numpy(np.float32)
        Wm = edf[cond_cols].to_numpy(np.float32)
        cyc = edf["Cycles_Since_New"].to_numpy(int)
        
        # 修复 onset: 用 Cumulative_WWs > 0 或后半段
        if "Cumulative_WWs" in edf.columns:
            cum_ww = edf["Cumulative_WWs"].to_numpy(int)
            onset = int(np.argmax(cum_ww > 0)) if (cum_ww > 0).any() else len(cyc) // 2
        else:
            onset = len(cyc) // 2  # 默认后半段为退化
        
        unit_data[esn] = {"X": X, "W": Wm, "cyc": cyc, "onset": onset}
        log(f"  ESN {esn}: {len(cyc)} 周期, onset={onset}")
    
    train_esns = esns[:max(1, len(esns)//2)]
    test_esns = esns[len(esns)//2:]
    
    # 训练数据
    all_train_X = []; train_tensors = []
    for esn in train_esns:
        ud = unit_data[esn]
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        all_train_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        for t in wt:
            if t < ud["onset"]:
                train_tensors.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))
    
    if len(train_tensors) < 10:
        log(f"  训练窗太少({len(train_tensors)})，用全部数据训练")
        for esn in train_esns:
            ud = unit_data[esn]
            X, Wm = ud["X"], ud["W"]
            wt = window_ends(X.shape[0], W, 1, STRIDE)
            for t in wt:
                train_tensors.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))
    
    # 归一化
    all_X = np.concatenate([unit_data[e]["X"] for e in train_esns], axis=0)
    mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
    all_W = np.concatenate([unit_data[e]["W"] for e in train_esns], axis=0)
    mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6
    
    norm_tensors = []
    for x_w, w_w in train_tensors:
        xn = (x_w - mu_x)/sigma_x; wn = (w_w - mu_w)/sigma_w
        norm_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    
    log(f"  训练: {len(norm_tensors)} 窗, 测试: {test_esns}")
    
    model = train_model(norm_tensors, len(sensors), use_film=True, cond_dim=len(cond_cols), seed=42)
    
    # 评测
    model.eval()
    late_max_l = []; full_max_l = []; results = {}
    for esn in test_esns:
        ud = unit_data[esn]
        X, Wm, cyc, onset = ud["X"], ud["W"], ud["cyc"], ud["onset"]
        if X.shape[0] < W: continue
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                x_hat, _, _ = model(ctxs, conds)
                sq = (ctxs - x_hat)**2
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_max = np.concatenate(all_max)[:len(wt)]
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= onset
        y_l = wt_cyc >= onset + 0.5*(cyc.max()-onset) if onset < cyc.max() else np.zeros(len(wt), dtype=bool)
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r = {"late_max": sa(y_l, all_max), "full_max": sa(y, all_max)}
        results[esn] = r
        if not np.isnan(r["late_max"]): late_max_l.append(r["late_max"])
        if not np.isnan(r["full_max"]): full_max_l.append(r["full_max"])
        log(f"  ESN {esn}: late={r['late_max']:.4f} full={r['full_max']:.4f}")
    
    summary = {"late_max": np.mean(late_max_l) if late_max_l else 0, "full_max": np.mean(full_max_l) if full_max_l else 0}
    log(f"  PHM2025 汇总: late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    with open(os.path.join(RESULTS_DIR, "cross_phm2025_fixed.json"), "w") as f:
        json.dump({"results": {"per_unit": results, "summary": summary}}, f, indent=2, default=str)
    del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ PHM2025 失败: {e}"); import traceback; traceback.print_exc()

# === PHM2024 修复版 ===
log("\n=== PHM2024 验证（修复版）===")
try:
    X_df = pd.read_csv("/root/autodl-tmp/data/PHM/X_train.csv")
    y_df = pd.read_csv("/root/autodl-tmp/data/PHM/y_train.csv")
    sensors = ["trq_measured","oat","mgt","pa","ias","np","ng"]
    df = X_df.merge(y_df[["id","faulty"]], on="id")
    
    normal = df[df["faulty"]==0]
    abnormal = df[df["faulty"]==1]
    log(f"  正常: {len(normal)}, 异常: {len(abnormal)}, 传感器: {len(sensors)}")
    
    X_normal = normal[sensors].to_numpy(np.float32)
    mu_x = X_normal.mean(axis=0); sigma_x = X_normal.std(axis=0) + 1e-6
    X_norm = (X_normal - mu_x) / sigma_x
    
    # 检查数据量
    if X_norm.shape[0] < W:
        log(f"  数据太少({X_norm.shape[0]})，跳过")
    else:
        train_tensors = []
        wt = window_ends(X_norm.shape[0], W, 1, STRIDE)
        for t in wt:
            train_tensors.append((torch.tensor(X_norm[t-W+1:t+1].T, dtype=torch.float32), None))
        
        log(f"  训练窗: {len(train_tensors)}")
        model = train_model(train_tensors, len(sensors), use_film=False, seed=42)
        
        model.eval()
        normal_err = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            batch = torch.stack([train_tensors[i][0] for i in wb]).cuda()
            with torch.no_grad():
                x_hat, _, _ = model(batch)
                normal_err.extend(((batch - x_hat)**2).mean(dim=(1,2)).cpu().numpy())
        normal_err = np.array(normal_err[:len(wt)])
        
        # 异常段
        X_abnorm = (abnormal[sensors].to_numpy(np.float32) - mu_x) / sigma_x
        if X_abnorm.shape[0] >= W:
            wt_ab = window_ends(X_abnorm.shape[0], W, 1, STRIDE)
            abnorm_err = []
            for bi in range(0, len(wt_ab), BS):
                wb = wt_ab[bi:bi+BS]
                batch = torch.stack([torch.tensor(X_abnorm[t-W+1:t+1].T, dtype=torch.float32) for t in wb]).cuda()
                with torch.no_grad():
                    x_hat, _, _ = model(batch)
                    abnorm_err.extend(((batch - x_hat)**2).mean(dim=(1,2)).cpu().numpy())
            abnorm_err = np.array(abnorm_err[:len(wt_ab)])
            
            y = np.concatenate([np.zeros(len(normal_err)), np.ones(len(abnorm_err))])
            s = np.concatenate([normal_err, abnorm_err])
            auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")
            log(f"  PHM2024 AUC: {auc:.4f}")
            log(f"  正常误差: {normal_err.mean():.6f}, 异常误差: {abnorm_err.mean():.6f}")
            
            with open(os.path.join(RESULTS_DIR, "cross_phm2024_fixed.json"), "w") as f:
                json.dump({"auc": float(auc), "normal_mean": float(normal_err.mean()), "abnormal_mean": float(abnorm_err.mean())}, f, indent=2)
        else:
            log(f"  异常数据太少({X_abnorm.shape[0]})，跳过")
        del model; torch.cuda.empty_cache()
except Exception as e:
    log(f"  ❌ PHM2024 失败: {e}"); import traceback; traceback.print_exc()

log("DONE")
