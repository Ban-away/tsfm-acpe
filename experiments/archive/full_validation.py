# -*- coding: utf-8 -*-
"""完整验证实验：统一 50 epoch，公平对比，每组独立 JSON。

实验矩阵（11 组）：
  A1/A2/A3: 最终方案 ×3 种子（mean±std）
  B: 消融-恢复InstanceNorm
  C: 消融-去VAE（确定性latent）
  D: 消融-去FiLM
  E: 冻结编码器（大模型驱动验证）
  F: 随机初始化编码器（大模型驱动验证）
  I: Chronos-2确定性基线（去VAE+去FiLM）
  G: CNN-AE基线（从头训练）
  H: iTransformer-VAE基线（从头训练）

统一配置：50 epoch, BS=64, W=90, STRIDE=60, latent=64, β=0.001
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg, fid=None):
    print(msg, flush=True)
    with open("/tmp/full_validation.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3
EPOCHS = 50; BS = 64; LATENT = 64; BETA = 0.001; DROP = 0.2; WD = 0.1
RESULTS_DIR = "/root/autodl-tmp/pilot/repo/runs/full_validation"
os.makedirs(RESULTS_DIR, exist_ok=True)

log("=== 完整验证实验启动 ===")
log(f"配置: {EPOCHS} epochs, BS={BS}, latent={LATENT}, β={BETA}, W={W}")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from sklearn.metrics import roc_auc_score
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/pilot/repo/runs/cache")

# === 统一数据加载 + 归一化 ===
log("加载数据...")
train_units = [2, 5, 10, 16, 18]
all_train_X = []; all_train_W = []; train_data = []
for u in train_units:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    all_train_X.append(X); all_train_W.append(Wm)
    wt = window_ends(X.shape[0], W, 1, STRIDE)
    for t in wt:
        if t+1 < len(cyc) and cyc[t+1] < N_CYC:
            train_data.append((X[t-W+1:t+1], Wm[t-W+1:t+1].mean(axis=0)))

all_X = np.concatenate(all_train_X, axis=0)
mu_x = all_X.mean(axis=0); sigma_x = all_X.std(axis=0) + 1e-6
all_W = np.concatenate(all_train_W, axis=0)
mu_w = all_W.mean(axis=0); sigma_w = all_W.std(axis=0) + 1e-6

train_tensors = []
for x_w, w_w in train_data:
    xn = (x_w - mu_x) / sigma_x; wn = (w_w - mu_w) / sigma_w
    train_tensors.append((torch.tensor(xn.T, dtype=torch.float32), torch.tensor(wn, dtype=torch.float32)))
log(f"训练: {len(train_tensors)} 窗, {N_CH} 通道 + {N_W} 工况")

TEST_UNITS = [11, 14, 15, 20]

# === 统一评测函数 ===
def evaluate(pipe, head, use_film, tag):
    pipe.model.eval(); head.eval()
    results = {}
    late_max_l = []; late_recon_l = []; full_max_l = []; full_recon_l = []
    
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []
        BS_E = 32
        for bi in range(0, len(wt), BS_E):
            wb = wt[bi:bi+BS_E]
            B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1] - mu_x) / sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(axis=0) - mu_w) / sigma_w, dtype=torch.float32) for t in wb]).cuda() if use_film else None
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, _, _, _ = head(h, conds)
                sq = (ctxs - x_hat) ** 2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_recon = np.concatenate(all_recon)[:len(wt)]
        all_max = np.concatenate(all_max)[:len(wt)]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        y = (wt + 1) >= t_s
        y_l = (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))
        def sa(yv, sv): return roc_auc_score(yv, sv) if len(np.unique(yv)) > 1 else float("nan")
        r = {"full_recon": sa(y, all_recon), "late_recon": sa(y_l, all_recon),
             "full_max": sa(y, all_max), "late_max": sa(y_l, all_max)}
        results[u] = r
        if not np.isnan(r["late_max"]): late_max_l.append(r["late_max"])
        if not np.isnan(r["late_recon"]): late_recon_l.append(r["late_recon"])
        if not np.isnan(r["full_max"]): full_max_l.append(r["full_max"])
        if not np.isnan(r["full_recon"]): full_recon_l.append(r["full_recon"])
    
    summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l),
               "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
    log(f"  [{tag}] late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    return {"per_unit": results, "summary": summary}

# === 统一模型组件 ===
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

def reset_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.02)
        if m.bias is not None: nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, std=0.02)

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True):
        super().__init__()
        self.use_vae = use_vae; self.use_film = use_film
        enc_dim = ns * dm
        if use_vae:
            self.to_mu = nn.Linear(enc_dim, lat)
            self.to_logvar = nn.Linear(enc_dim, lat)
        else:
            self.to_z = nn.Sequential(nn.Linear(enc_dim, lat), nn.GELU(), nn.Dropout(drop))
        if use_film:
            self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    
    def forward(self, h, cond=None):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        if self.use_vae:
            mu = self.to_mu(flat); logvar = self.to_logvar(flat)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        else:
            mu = logvar = None; z = self.to_z(flat)
        if self.use_film and cond is not None:
            gp = self.film(cond)
            gamma, beta = gp.chunk(2, dim=-1)
            z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

# === Chronos-2 实验函数 ===
N_S = N_CH  # 会动态更新
def run_chronos_exp(exp_id, seed, remove_in, use_vae, use_film, freeze, random_init, tag):
    global N_S
    log(f"\n--- {exp_id}: {tag} (seed={seed}) ---")
    set_seed(seed)
    
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    
    if remove_in:
        for nm, mod in list(pipe.model.named_modules()):
            if isinstance(mod, InstanceNorm):
                parts = nm.split('.'); parent = pipe.model
                for p in parts[:-1]: parent = getattr(parent, p)
                setattr(parent, parts[-1], IdentityNorm())
    
    if random_init:
        pipe.model.apply(reset_weights)
        log("  编码器随机初始化")
    if freeze:
        for p in pipe.model.parameters(): p.requires_grad = False
        log("  编码器冻结")
    
    pipe.model.train()
    
    # 探测形状
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, _, D_M = h0.shape
    
    head = UnifiedHead(N_S, D_M, W, LATENT, N_W, DROP, use_vae, use_film).cuda()
    
    if freeze:
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=WD)
    else:
        opt = torch.optim.AdamW([
            {"params": pipe.model.parameters(), "lr": 5e-4},
            {"params": head.parameters(), "lr": 1e-3},
        ], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda() if use_film else None
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, mu_z, logvar_z, z = head(h, conds)
                recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
                if use_vae:
                    kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
                    loss = recon + BETA * kl
                else:
                    loss = recon
                opt.zero_grad(); loss.backward()
                if not freeze:
                    torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
                opt.step()
        sched.step()
        if (ep+1) % 10 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    results = evaluate(pipe, head, use_film, tag)
    
    # 保存
    config = {"exp_id": exp_id, "seed": seed, "remove_in": remove_in, "use_vae": use_vae,
              "use_film": use_film, "freeze": freeze, "random_init": random_init,
              "epochs": EPOCHS, "bs": BS, "latent": LATENT, "beta": BETA, "lr_enc": "5e-4" if not freeze else "0",
              "lr_vae": "1e-3", "wd": WD, "drop": DROP}
    out = {"config": config, "results": results}
    fpath = os.path.join(RESULTS_DIR, f"{exp_id}.json")
    with open(fpath, "w") as f:
        json.dump(out, f, indent=2)
    log(f"  保存: {fpath}")
    
    del pipe, head
    torch.cuda.empty_cache()
    return results

# === CNN-AE 实验 ===
class CNNAE(nn.Module):
    def __init__(self, n_ch=14, win=90, latent=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(n_ch,32,3,padding=1), nn.ReLU(), nn.Conv1d(32,16,3,stride=2,padding=1), nn.ReLU())
        self.to_latent = nn.Linear(16*(win//2), latent)
        self.from_latent = nn.Linear(latent, 16*(win//2))
        self.dec = nn.Sequential(nn.ConvTranspose1d(16,32,3,stride=2,padding=1,output_padding=1), nn.ReLU(), nn.Conv1d(32,n_ch,3,padding=1))
        self.win_half = win // 2
    def forward(self, x):
        B = x.shape[0]
        h = self.enc(x).flatten(1)
        z = self.to_latent(h)
        h2 = self.from_latent(z).reshape(B,16,self.win_half)
        return self.dec(h2), z

def run_cnn_ae(seed):
    log(f"\n--- G: CNN-AE 基线 (seed={seed}) ---")
    set_seed(seed)
    model = CNNAE(N_CH, W, LATENT).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    # 只用传感器（无工况）
    train_x = [t[0] for t in train_tensors]
    
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_x))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            batch = torch.stack([train_x[i] for i in idx]).cuda()
            x_hat, z = model(batch)
            loss = nn.functional.mse_loss(x_hat, batch)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    
    model.eval()
    late_max_l = []; full_max_l = []; late_recon_l = []; full_recon_l = []
    results = {}
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, cyc = ud["X"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            batch = torch.stack([torch.tensor(((X[t-W+1:t+1] - mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                x_hat, _ = model(batch)
                sq = (batch - x_hat)**2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_recon = np.concatenate(all_recon)[:len(wt)]
        all_max = np.concatenate(all_max)[:len(wt)]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        y = (wt+1) >= t_s; y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r = {"full_recon": sa(y,all_recon), "late_recon": sa(y_l,all_recon), "full_max": sa(y,all_max), "late_max": sa(y_l,all_max)}
        results[u] = r
        for k,lst in [("late_max",late_max_l),("late_recon",late_recon_l),("full_max",full_max_l),("full_recon",full_recon_l)]:
            if not np.isnan(r[k]): lst.append(r[k])
    
    summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l), "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
    log(f"  [CNN-AE] late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    config = {"exp_id": "G_cnn_ae", "seed": seed, "model": "CNN-AE", "epochs": EPOCHS, "bs": BS, "latent": LATENT, "lr": "1e-3"}
    out = {"config": config, "results": {"per_unit": results, "summary": summary}}
    with open(os.path.join(RESULTS_DIR, "G_cnn_ae.json"), "w") as f:
        json.dump(out, f, indent=2)
    del model; torch.cuda.empty_cache()

# === iTrans-VAE 实验 ===
class iTransVAE(nn.Module):
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=64, drop=0.1):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent)
        self.to_logvar = nn.Linear(enc_dim, latent)
        self.from_latent = nn.Linear(latent, enc_dim)
        self.recon = nn.Linear(d_model, win)
    def forward(self, x):
        B = x.shape[0]
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        h_flat = h.reshape(B, -1)
        mu = self.to_mu(h_flat); logvar = self.to_logvar(h_flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h_dec), mu, logvar

def run_itrans_vae(seed):
    log(f"\n--- H: iTrans-VAE 基线 (seed={seed}) ---")
    set_seed(seed)
    model = iTransVAE(N_CH, W, 128, 4, 3, LATENT, 0.1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    train_x = [t[0] for t in train_tensors]
    
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_x))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            batch = torch.stack([train_x[i] for i in idx]).cuda()
            x_hat, mu_z, logvar = model(batch)
            recon = nn.functional.mse_loss(x_hat, batch, reduction='none').sum(dim=(1,2)).mean()
            kl = -0.5 * (1 + logvar - mu_z**2 - logvar.exp()).sum(dim=1).mean()
            loss = recon + BETA * kl
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    
    model.eval()
    late_max_l = []; full_max_l = []; late_recon_l = []; full_recon_l = []
    results = {}
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, cyc = ud["X"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            batch = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                x_hat, _, _ = model(batch)
                sq = (batch - x_hat)**2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        all_recon = np.concatenate(all_recon)[:len(wt)]
        all_max = np.concatenate(all_max)[:len(wt)]
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        y = (wt+1) >= t_s; y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        r = {"full_recon": sa(y,all_recon), "late_recon": sa(y_l,all_recon), "full_max": sa(y,all_max), "late_max": sa(y_l,all_max)}
        results[u] = r
        for k,lst in [("late_max",late_max_l),("late_recon",late_recon_l),("full_max",full_max_l),("full_recon",full_recon_l)]:
            if not np.isnan(r[k]): lst.append(r[k])
    
    summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l), "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
    log(f"  [iTrans-VAE] late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    config = {"exp_id": "H_itrans_vae", "seed": seed, "model": "iTransformer-VAE", "epochs": EPOCHS, "bs": BS, "latent": LATENT, "beta": BETA, "lr": "1e-3"}
    out = {"config": config, "results": {"per_unit": results, "summary": summary}}
    with open(os.path.join(RESULTS_DIR, "H_itrans_vae.json"), "w") as f:
        json.dump(out, f, indent=2)
    del model; torch.cuda.empty_cache()

# === 主循环：执行所有实验 ===
experiments = [
    ("A_final_s42", 42, True, True, True, False, False, "最终方案 seed42"),
    ("A_final_s123", 123, True, True, True, False, False, "最终方案 seed123"),
    ("A_final_s2024", 2024, True, True, True, False, False, "最终方案 seed2024"),
    ("B_ablation_restoreIN", 42, False, True, True, False, False, "消融-恢复IN"),
    ("C_ablation_noVAE", 42, True, False, True, False, False, "消融-去VAE"),
    ("D_ablation_noFiLM", 42, True, True, False, False, False, "消融-去FiLM"),
    ("E_frozen_encoder", 42, True, True, True, True, False, "冻结编码器"),
    ("F_random_init", 42, True, True, True, False, True, "随机初始化"),
    ("I_chronos_deterministic", 42, True, False, False, False, False, "确定性基线"),
]

log(f"\n开始执行 {len(experiments)} 组 Chronos-2 实验 + 2 组小模型实验")
t_total = time.time()

for exp_id, seed, ri, uv, uf, fz, rnd, tag in experiments:
    try:
        run_chronos_exp(exp_id, seed, ri, uv, uf, fz, rnd, tag)
    except Exception as e:
        log(f"  ❌ {exp_id} 失败: {e}")

# 小模型实验
try: run_cnn_ae(42)
except Exception as e: log(f"  ❌ CNN-AE 失败: {e}")
try: run_itrans_vae(42)
except Exception as e: log(f"  ❌ iTrans-VAE 失败: {e}")

log(f"\n=== 全部完成 ({(time.time()-t_total)/60:.1f} 分钟) ===")

# === 汇总 ===
log("生成汇总...")
all_results = {}
for fname in os.listdir(RESULTS_DIR):
    if fname.endswith(".json"):
        with open(os.path.join(RESULTS_DIR, fname)) as f:
            all_results[fname.replace(".json","")] = json.load(f)

# A 组多种子统计
a_seeds = []
for k in ["A_final_s42", "A_final_s123", "A_final_s2024"]:
    if k in all_results:
        s = all_results[k]["results"]["summary"]
        a_seeds.append(s)

if len(a_seeds) >= 2:
    import statistics
    a_summary = {
        "late_max_mean": statistics.mean([s["late_max"] for s in a_seeds]),
        "late_max_std": statistics.stdev([s["late_max"] for s in a_seeds]),
        "full_max_mean": statistics.mean([s["full_max"] for s in a_seeds]),
        "full_max_std": statistics.stdev([s["full_max"] for s in a_seeds]),
        "late_recon_mean": statistics.mean([s["late_recon"] for s in a_seeds]),
        "full_recon_mean": statistics.mean([s["full_recon"] for s in a_seeds]),
        "n_seeds": len(a_seeds),
    }
    log(f"\n=== A 组多种子统计 ===")
    log(f"  late_max: {a_summary['late_max_mean']:.4f} ± {a_summary['late_max_std']:.4f}")
    log(f"  full_max: {a_summary['full_max_mean']:.4f} ± {a_summary['full_max_std']:.4f}")
    all_results["_multi_seed_summary"] = a_summary

with open(os.path.join(RESULTS_DIR, "ALL_RESULTS.json"), "w") as f:
    json.dump(all_results, f, indent=2)
log(f"汇总保存: {RESULTS_DIR}/ALL_RESULTS.json")
log("DONE")
