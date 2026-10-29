# -*- coding: utf-8 -*-
"""跨数据集验证：C-MAPSS FD001（单工况）+ FD004（多工况）。

验证 VAE+FiLM 改进方案的跨数据集泛化性：
- FD001: iTrans-VAE（单工况，无FiLM）
- FD004: iTrans-VAE+FiLM（多工况）

统一配置：β=0.001, latent=64, 50ep（与N-CMAPSS一致）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/cross_dataset.log", "a") as f:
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

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score

# === C-MAPSS 数据加载函数 ===
def load_cmapss_data(fd, max_train=80, max_test=20):
    """加载 C-MAPSS 数据，返回适配器 + 训练/测试数据 + 归一化统计。"""
    data_dir = "/root/autodl-tmp/pilot/data/C-MAPSS"
    
    # 读取原始数据
    import pandas as pd
    names = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train_df = pd.read_csv(os.path.join(data_dir, f"train_{fd}.txt"), sep=r"\s+", header=None, names=names)
    
    # 剔除近零方差通道
    EXCLUDE = {"s1","s5","s6","s10","s16","s18","s19"}
    KEEP = [f"s{i}" for i in range(1,22) if f"s{i}" not in EXCLUDE]
    OP = ["op1", "op2", "op3"]
    
    all_units = sorted(train_df["unit"].unique())
    train_units = all_units[:max_train]
    test_units = all_units[max_train:max_train+max_test]
    
    # 计算 onset (RUL < 125)
    def get_onset(u):
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        n = len(udf)
        rul = n - np.arange(n)  # 简化：train段 RUL = n-i
        onset = int(np.argmax(rul < 125)) if (rul < 125).any() else n
        return onset
    
    # 收集训练数据（健康段）
    all_train_X = []; train_windows = []
    for u in train_units:
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32)
        Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int)
        onset = get_onset(u)
        all_train_X.append(X)
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        for t in wt:
            if t < onset:  # 健康段
                train_windows.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))
    
    # 归一化
    all_X = np.concatenate(all_train_X, axis=0)
    mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
    all_W_list = []
    for u in train_units:
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        all_W_list.append(udf[OP].to_numpy(np.float32))
    all_W = np.concatenate(all_W_list, axis=0)
    mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6
    
    N_CH = len(KEEP); N_W_DIM = len(OP)
    
    # 准备训练 tensor
    train_tensors = []
    for x_w, w_w in train_windows:
        xn = (x_w - mu_x) / sigma_x; wn = (w_w - mu_w) / sigma_w
        train_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
    
    # 准备测试数据
    test_data = []
    for u in test_units:
        udf = train_df[train_df["unit"]==u].sort_values("cycle")
        X = udf[KEEP].to_numpy(np.float32)
        Wm = udf[OP].to_numpy(np.float32)
        cyc = udf["cycle"].to_numpy(int)
        onset = get_onset(u)
        test_data.append({"unit": u, "X": X, "W": Wm, "cyc": cyc, "onset": onset})
    
    log(f"  {fd}: {len(train_units)} train, {len(test_units)} test, {len(train_windows)} train windows, {N_CH} ch, {N_W_DIM} cond")
    
    return train_tensors, test_data, mu_x, sigma_x, mu_w, sigma_w, N_CH, N_W_DIM

# === 模型 ===
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch, win, d_model=128, nhead=4, num_layers=3, latent=64, cond_dim=3, drop=0.1, use_film=True):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model; self.use_film = use_film
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent); self.to_logvar = nn.Linear(enc_dim, latent)
        if use_film:
            self.film = nn.Linear(cond_dim, latent * 2)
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

# === 实验函数 ===
def run_cross_validation(fd, use_film, seed=42):
    log(f"\n=== {fd}: iTrans-VAE{'+FiLM' if use_film else ''} (seed={seed}) ===")
    set_seed(seed)
    
    train_tensors, test_data, mu_x, sigma_x, mu_w, sigma_w, N_CH, N_W_DIM = load_cmapss_data(fd)
    
    model = iTransVAEFiLM(N_CH, W, 128, 4, 3, LATENT, N_W_DIM, 0.1, use_film).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_tensors))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            batch_x = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            batch_w = torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            x_hat, mu_z, logvar = model(batch_x, batch_w)
            recon = nn.functional.mse_loss(x_hat, batch_x, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar - mu_z**2 - logvar.exp()).sum(dim=1).mean()
            loss = recon + BETA * kl
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if (ep+1) % 10 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    model.eval()
    results = {}; late_max_l = []; full_max_l = []; late_recon_l = []; full_recon_l = []
    
    for td in test_data:
        u = td["unit"]; X = td["X"]; Wm = td["W"]; cyc = td["cyc"]; onset = td["onset"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        
        all_recon = []; all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            batch_x = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            batch_w = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            with torch.no_grad():
                x_hat, _, _ = model(batch_x, batch_w)
                sq = (batch_x - x_hat)**2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_recon = np.concatenate(all_recon)[:len(wt)]
        all_max = np.concatenate(all_max)[:len(wt)]
        
        # onset 在行号（cyc 是周期，onset 是周期号）
        # wt 是行号，需要转 cyc
        wt_cyc = np.array([cyc[t] for t in wt])
        y = wt_cyc >= onset
        y_l = wt_cyc >= onset + 0.5 * (cyc.max() - onset)
        
        def sa(yv, sv): return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
        r = {"full_recon": sa(y, all_recon), "late_recon": sa(y_l, all_recon),
             "full_max": sa(y, all_max), "late_max": sa(y_l, all_max)}
        results[u] = r
        for k, lst in [("late_max", late_max_l), ("late_recon", late_recon_l), ("full_max", full_max_l), ("full_recon", full_recon_l)]:
            if not np.isnan(r[k]): lst.append(r[k])
    
    summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l),
               "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
    n_test = len(test_data)
    log(f"  {fd} ({n_test} test units): late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    config = {"exp_id": f"cross_{fd}", "seed": seed, "model": f"iTrans-VAE{'+FiLM' if use_film else ''}",
              "dataset": fd, "epochs": EPOCHS, "latent": LATENT, "beta": BETA, "lr": "1e-3", "use_film": use_film}
    out = {"config": config, "results": {"per_unit": results, "summary": summary}}
    with open(os.path.join(RESULTS_DIR, f"cross_{fd}.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"  保存: cross_{fd}.json")
    
    del model; torch.cuda.empty_cache()
    return summary

# === 执行 ===
log("=== 跨数据集验证（C-MAPSS）===")

# FD001: 单工况，iTrans-VAE（无FiLM）
try:
    r1 = run_cross_validation("FD001", use_film=False, seed=42)
except Exception as e:
    log(f"  ❌ FD001 失败: {e}")
    import traceback; traceback.print_exc()

# FD004: 多工况，iTrans-VAE+FiLM
try:
    r2 = run_cross_validation("FD004", use_film=True, seed=42)
except Exception as e:
    log(f"  ❌ FD004 失败: {e}")
    import traceback; traceback.print_exc()

log(f"\n=== 跨数据集验证汇总 ===")
log(f"  N-CMAPSS DS02 (参考): late_max=0.958")
log(f"  C-MAPSS FD001 (单工况): late_max={r1['late_max']:.4f}" if r1 else "  FD001: 失败")
log(f"  C-MAPSS FD004 (多工况): late_max={r2['late_max']:.4f}" if r2 else "  FD004: 失败")
log("DONE")
