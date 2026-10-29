# -*- coding: utf-8 -*-
"""补做验证：iTrans-VAE+FiLM 对照 + 检测延迟指标。

补做1: iTrans-VAE+FiLM — 回答"小模型+FiLM 能否到 0.95+"
补做2: 检测延迟 — 燃机核心实用指标（提前多少周期预警）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/supplement.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3
EPOCHS = 50; BS = 64; LATENT = 64; BETA = 0.001; WD = 0.1; DROP = 0.2
RESULTS_DIR = "/root/autodl-tmp/pilot/repo/runs/full_validation"
os.makedirs(RESULTS_DIR, exist_ok=True)

log("=== 补做验证启动 ===")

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

# 数据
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
log(f"训练: {len(train_tensors)} 窗")

TEST_UNITS = [11, 14, 15, 20]

# ============ 补做1: iTrans-VAE+FiLM ============
class iTransVAEFiLM(nn.Module):
    def __init__(self, n_ch=14, win=90, d_model=128, nhead=4, num_layers=3, latent=64, cond_dim=4, drop=0.1):
        super().__init__()
        self.n_ch = n_ch; self.d_model = d_model
        self.var_embed = nn.Linear(win, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256, dropout=drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
        enc_dim = n_ch * d_model
        self.to_mu = nn.Linear(enc_dim, latent)
        self.to_logvar = nn.Linear(enc_dim, latent)
        self.film = nn.Linear(cond_dim, latent * 2)
        self.from_latent = nn.Linear(latent, enc_dim)
        self.recon = nn.Linear(d_model, win)
    
    def forward(self, x, cond):
        B = x.shape[0]
        h = self.var_embed(x) + self.pos_embed
        h = self.encoder(h)
        h_flat = h.reshape(B, -1)
        mu = self.to_mu(h_flat); logvar = self.to_logvar(h_flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        gp = self.film(cond)
        gamma, beta = gp.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.n_ch, self.d_model)
        return self.recon(h_dec), mu, logvar

def run_itrans_vae_film(seed=42):
    log(f"\n=== 补做1: iTrans-VAE+FiLM (seed={seed}) ===")
    set_seed(seed)
    model = iTransVAEFiLM(N_CH, W, 128, 4, 3, LATENT, N_W, 0.1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_tensors))
        model.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]
            batch_x = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            batch_w = torch.stack([train_tensors[i][1] for i in idx]).cuda()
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
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []
        for bi in range(0, len(wt), BS):
            wb = wt[bi:bi+BS]
            batch_x = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            batch_w = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda()
            with torch.no_grad():
                x_hat, _, _ = model(batch_x, batch_w)
                sq = (batch_x - x_hat)**2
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
    log(f"  iTrans-VAE+FiLM: late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    config = {"exp_id": "J_itrans_vae_film", "seed": seed, "model": "iTransformer-VAE+FiLM", "epochs": EPOCHS, "latent": LATENT, "beta": BETA, "lr": "1e-3"}
    out = {"config": config, "results": {"per_unit": results, "summary": summary}}
    with open(os.path.join(RESULTS_DIR, "J_itrans_vae_film.json"), "w") as f:
        json.dump(out, f, indent=2)
    log(f"  保存: J_itrans_vae_film.json")
    del model; torch.cuda.empty_cache()
    return summary

# ============ 补做2: 检测延迟指标 ============
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype),
                   torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class ChronosVAECondHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); logvar = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        gp = self.film(cond)
        gamma, beta = gp.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

def run_detection_delay(seed=42):
    log(f"\n=== 补做2: 检测延迟指标 (seed={seed}) ===")
    set_seed(seed)
    
    pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
    for nm, mod in list(pipe.model.named_modules()):
        if isinstance(mod, InstanceNorm):
            parts = nm.split('.'); parent = pipe.model
            for p in parts[:-1]: parent = getattr(parent, p)
            setattr(parent, parts[-1], IdentityNorm())
    pipe.model.train()
    
    ud0 = adapter.load_unit(2)
    ctx0 = torch.tensor(((ud0["X"][:W] - mu_x) / sigma_x).T, dtype=torch.float32).cuda()
    gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
    with torch.enable_grad():
        h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
    N_S, _, D_M = h0.shape
    
    head = ChronosVAECondHead(N_S, D_M, W, LATENT, N_W, DROP).cuda()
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
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, mu_z, logvar_z, z = head(h, conds)
                recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
                loss = recon + BETA * kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
                opt.step()
        sched.step()
        if (ep+1) % 10 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测 + 检测延迟
    pipe.model.eval(); head.eval()
    
    # 先用训练集健康段定阈值
    log("  计算健康段阈值...")
    healthy_errors = []
    for ctx_t, cond_t in train_tensors:
        ctx = ctx_t.cuda().unsqueeze(0)
        cond = cond_t.cuda().unsqueeze(0)
        context = ctx.reshape(N_S, W)
        gid = torch.zeros(N_S, dtype=torch.long).cuda()
        with torch.no_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            x_hat, _, _, _ = head(h, cond)
            err = ((ctx - x_hat)**2).mean(dim=2).max(dim=1).values.item()
        healthy_errors.append(err)
    healthy_errors = np.array(healthy_errors)
    
    thresholds = {
        "P95": np.percentile(healthy_errors, 95),
        "P99": np.percentile(healthy_errors, 99),
        "mean+3sigma": healthy_errors.mean() + 3 * healthy_errors.std(),
    }
    log(f"  阈值: P95={thresholds['P95']:.6f} P99={thresholds['P99']:.6f} mean+3σ={thresholds['mean+3sigma']:.6f}")
    
    # 逐机组检测延迟
    delay_results = {}
    K = 3  # 连续 k 窗超阈值才告警
    
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        
        # 逐窗口误差
        errors = []
        BS_E = 32
        for bi in range(0, len(wt), BS_E):
            wb = wt[bi:bi+BS_E]
            B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, _, _, _ = head(h, conds)
                sq = (ctxs - x_hat)**2
                errors.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
        errors = np.array(errors[:len(wt)])
        
        lab = label_row(labels_df, u)
        t_s = int(lab.t_s_row) - ud["first_row"]
        
        # AUC
        y = (wt+1) >= t_s; y_l = (wt+1) >= (t_s + 0.5*(len(X)-t_s))
        def sa(yv,sv): return roc_auc_score(yv,sv) if len(np.unique(yv))>1 else float("nan")
        auc_full = sa(y, errors); auc_late = sa(y_l, errors)
        
        # 检测延迟（多种阈值）
        delays = {}
        for thr_name, thr_val in thresholds.items():
            consecutive = 0; alarm_idx = -1
            for i, e in enumerate(errors):
                if e > thr_val:
                    consecutive += 1
                    if consecutive >= K and alarm_idx < 0:
                        alarm_idx = i
                else:
                    consecutive = 0
            
            if alarm_idx >= 0:
                alarm_cycle = wt[alarm_idx] + 1  # 1-based
                delay_cycles = alarm_cycle - t_s
                delays[thr_name] = {
                    "alarm_cycle": int(alarm_cycle),
                    "t_s_cycle": int(t_s),
                    "delay_cycles": int(delay_cycles),
                    "early_warning": delay_cycles < 0,  # 负值=提前预警
                    "lead_cycles": int(-delay_cycles) if delay_cycles < 0 else 0,
                }
            else:
                delays[thr_name] = {"alarm_cycle": -1, "delay_cycles": None, "early_warning": False}
        
        delay_results[u] = {
            "n_windows": len(wt),
            "t_s_cycle": int(t_s),
            "auc_full": float(auc_full) if not np.isnan(auc_full) else None,
            "auc_late": float(auc_late) if not np.isnan(auc_late) else None,
            "delays": delays,
            "errors_stats": {"min": float(errors.min()), "max": float(errors.max()), "mean": float(errors.mean())},
        }
        
        log(f"  u{u}: AUC={auc_late:.4f}, P99延迟={delays['P99']['delay_cycles']}, 提前={delays['P99']['lead_cycles']}周期")
    
    # 汇总
    summary = {
        "thresholds": thresholds,
        "k_consecutive": K,
        "per_unit": delay_results,
    }
    
    config = {"exp_id": "K_detection_delay", "seed": seed, "model": "Chronos-VAE-FiLM", "epochs": EPOCHS, "k": K, "thresholds": list(thresholds.keys())}
    out = {"config": config, "results": summary}
    with open(os.path.join(RESULTS_DIR, "K_detection_delay.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"  保存: K_detection_delay.json")
    
    del pipe, head; torch.cuda.empty_cache()
    return summary

# ============ 执行 ============
log("开始补做验证...")

# 补做1: iTrans-VAE+FiLM
try:
    itrans_film_result = run_itrans_vae_film(42)
except Exception as e:
    log(f"  ❌ iTrans-VAE+FiLM 失败: {e}")
    itrans_film_result = None

# 补做2: 检测延迟
try:
    delay_result = run_detection_delay(42)
except Exception as e:
    log(f"  ❌ 检测延迟失败: {e}")
    delay_result = None

# 汇总对比
log("\n=== 补做验证汇总 ===")
if itrans_film_result:
    log(f"iTrans-VAE+FiLM: late_max={itrans_film_result['late_max']:.4f} full_max={itrans_film_result['full_max']:.4f}")
    log(f"Chronos-VAE-FiLM: late_max=0.961 full_max=0.853")
    diff_late = 0.961 - itrans_film_result['late_max']
    diff_full = 0.853 - itrans_film_result['full_max']
    log(f"差值: late={diff_late:+.4f} full={diff_full:+.4f}")
    if diff_late > 0.03:
        log("✅ 大模型+FiLM 显著优于小模型+FiLM → 大模型优势坐实")
    elif diff_late > 0.01:
        log("⚠️ 大模型略优 → 需谨慎论证")
    else:
        log("⚠️ 大模型优势不明显 → 需重构叙事")

if delay_result:
    log(f"\n检测延迟汇总 (k={delay_result['k_consecutive']}, P99阈值):")
    for u, r in delay_result['per_unit'].items():
        d = r['delays']['P99']
        log(f"  u{u}: t_s={r['t_s_cycle']}, 告警={d['alarm_cycle']}, 延迟={d['delay_cycles']}, 提前={d['lead_cycles']}周期")

log("\nDONE")
