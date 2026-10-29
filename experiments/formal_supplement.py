# -*- coding: utf-8 -*-
"""全量正式实验补充：A组追加种子 + Chronos超参扫描 + 检测延迟多阈值。

在已有14组验证基础上补充：
1. A4/A5: 最终方案 ×2 种子（5种子总计）
2. Chronos β扫描（0.01/0.05）
3. Chronos latent扫描（32/128）
4. 检测延迟多阈值（P95/P99/3σ × k=1/3/5）
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

def log(msg):
    print(msg, flush=True)
    with open("/tmp/formal_full.log", "a") as f:
        f.write(f"{time.time():.0f}: {msg}\n")

def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.deterministic = True

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/pilot/repo/src")

DS02 = "/root/autodl-tmp/pilot/data/N-CMAPSS_DS02-006.h5"
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
W = 90; STRIDE = 60; N_CYC = 3; EPOCHS = 50; BS = 64; WD = 0.1; DROP = 0.2
RESULTS_DIR = "/root/autodl-tmp/pilot/repo/runs/full_validation"
os.makedirs(RESULTS_DIR, exist_ok=True)

log("=== 全量正式实验补充 ===")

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

# 模型组件
class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1],1,device=x.device,dtype=x.dtype), torch.ones(*s[:-1],1,device=x.device,dtype=x.dtype))
    def inverse(self, x, loc_scale): return x

class VAECondHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
    def forward(self, h, cond):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); logvar = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        gp = self.film(cond); gamma, beta = gp.chunk(2, dim=-1)
        z = z * (1 + gamma) + beta
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), mu, logvar, z

N_S = N_CH
def run_exp(exp_id, seed, latent, beta, tag, compute_delay=False):
    global N_S
    log(f"\n--- {exp_id}: {tag} (seed={seed}, latent={latent}, β={beta}) ---")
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
    
    head = VAECondHead(N_S, D_M, W, latent, N_W, DROP).cuda()
    opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": 5e-4}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = np.random.permutation(len(train_tensors))
        pipe.model.train(); head.train()
        for bi in range(0, len(perm), BS):
            idx = perm[bi:bi+BS]; B = len(idx)
            ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
            conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.enable_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, mu_z, logvar_z, z = head(h, conds)
                recon = nn.functional.mse_loss(x_hat, ctxs, reduction='none').sum(dim=(1,2)).mean()
                kl = -0.5 * (1 + logvar_z - mu_z**2 - logvar_z.exp()).sum(dim=1).mean()
                loss = recon + beta * kl
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), 1.0)
                opt.step()
        sched.step()
        if (ep+1) % 10 == 0:
            log(f"  Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")
    
    # 评测
    pipe.model.eval(); head.eval()
    results = {}; late_max_l = []; full_max_l = []; late_recon_l = []; full_recon_l = []
    delay_data = {}
    
    for u in TEST_UNITS:
        ud = adapter.load_unit(u)
        X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = window_ends(X.shape[0], W, 1, STRIDE)
        all_recon = []; all_max = []; all_errors = []
        BS_E = 32
        for bi in range(0, len(wt), BS_E):
            wb = wt[bi:bi+BS_E]; B = len(wb)
            ctxs = torch.stack([torch.tensor(((X[t-W+1:t+1]-mu_x)/sigma_x).T, dtype=torch.float32) for t in wb]).cuda()
            conds = torch.stack([torch.tensor((Wm[t-W+1:t+1].mean(0)-mu_w)/sigma_w, dtype=torch.float32) for t in wb]).cuda()
            context = ctxs.reshape(B * N_S, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            with torch.no_grad():
                h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
                x_hat, _, _, _ = head(h, conds)
                sq = (ctxs - x_hat)**2
                all_recon.append(sq.mean(dim=(1,2)).cpu().numpy())
                all_max.append(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
                if compute_delay:
                    all_errors.extend(sq.mean(dim=2).max(dim=1).values.cpu().numpy())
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
        
        if compute_delay:
            all_errors = np.array(all_errors[:len(wt)])
            wt_cyc = np.array([cyc[t] for t in wt])
            t_s_cyc = int(cyc[t_s]) if 0 <= t_s < len(cyc) else -1
            healthy_mask = wt_cyc < t_s_cyc if t_s_cyc > 0 else np.zeros(len(wt), dtype=bool)
            
            delays = {}
            if healthy_mask.sum() > 10:
                errs_h = all_errors[healthy_mask]
                for thr_name, thr_val in [("P95", np.percentile(errs_h, 95)), ("P99", np.percentile(errs_h, 99)), ("mean3s", errs_h.mean()+3*errs_h.std())]:
                    for k_val in [1, 3, 5]:
                        consec = 0; alarm_idx = -1
                        for i, e in enumerate(all_errors):
                            if e > thr_val:
                                consec += 1
                                if consec >= k_val and alarm_idx < 0:
                                    alarm_idx = i
                            else:
                                consec = 0
                        if alarm_idx >= 0:
                            alarm_cyc = int(wt_cyc[alarm_idx])
                            dc = alarm_cyc - t_s_cyc
                            delays[f"{thr_name}_k{k_val}"] = {"alarm_cyc": alarm_cyc, "t_s_cyc": t_s_cyc, "delay": dc, "lead": max(0,-dc), "early": dc<0}
                        else:
                            delays[f"{thr_name}_k{k_val}"] = {"alarm_cyc": -1, "delay": None}
            
            delay_data[u] = {"t_s_cyc": t_s_cyc, "total_cyc": int(cyc.max()), "delays": delays}
    
    summary = {"late_max": np.mean(late_max_l), "late_recon": np.mean(late_recon_l), "full_max": np.mean(full_max_l), "full_recon": np.mean(full_recon_l)}
    log(f"  [{tag}] late_max={summary['late_max']:.4f} full_max={summary['full_max']:.4f}")
    
    config = {"exp_id": exp_id, "seed": seed, "latent": latent, "beta": beta, "epochs": EPOCHS, "lr_enc": "5e-4", "lr_vae": "1e-3", "wd": WD}
    out = {"config": config, "results": {"per_unit": results, "summary": summary}}
    if compute_delay and delay_data:
        out["detection_delay"] = delay_data
    with open(os.path.join(RESULTS_DIR, f"{exp_id}.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)
    log(f"  保存: {exp_id}.json")
    
    del pipe, head; torch.cuda.empty_cache()
    return summary

# === 实验列表 ===
experiments = [
    ("A_final_s2026", 2026, 64, 0.001, "最终方案 seed2026", False),
    ("A_final_s7", 7, 64, 0.001, "最终方案 seed7", False),
    ("scan_beta_0.01", 42, 64, 0.01, "Chronos β=0.01", False),
    ("scan_beta_0.05", 42, 64, 0.05, "Chronos β=0.05", False),
    ("scan_latent_32", 42, 32, 0.001, "Chronos latent=32", False),
    ("scan_latent_128", 42, 128, 0.001, "Chronos latent=128", False),
    ("delay_multi_threshold", 42, 64, 0.001, "检测延迟多阈值", True),
]

log(f"开始执行 {len(experiments)} 组实验...")
t_total = time.time()

for exp_id, seed, lat, beta, tag, delay in experiments:
    try:
        run_exp(exp_id, seed, lat, beta, tag, compute_delay=delay)
    except Exception as e:
        log(f"  ❌ {exp_id} 失败: {e}")
        import traceback; traceback.print_exc()

log(f"\n=== 全部完成 ({(time.time()-t_total)/60:.1f} 分钟) ===")

# 汇总
log("生成汇总...")
all_results = {}
for fname in os.listdir(RESULTS_DIR):
    if fname.endswith(".json") and fname != "ALL_RESULTS.json":
        with open(os.path.join(RESULTS_DIR, fname)) as f:
            all_results[fname.replace(".json","")] = json.load(f)

# A组5种子统计
a_seeds = []
for s in [42, 123, 2024, 2026, 7]:
    k = f"A_final_s{s}"
    if k in all_results and "summary" in all_results[k].get("results",{}):
        a_seeds.append(all_results[k]["results"]["summary"])

if len(a_seeds) >= 2:
    import statistics
    a_stat = {
        "late_max_mean": statistics.mean([s["late_max"] for s in a_seeds]),
        "late_max_std": statistics.stdev([s["late_max"] for s in a_seeds]) if len(a_seeds)>1 else 0,
        "full_max_mean": statistics.mean([s["full_max"] for s in a_seeds]),
        "full_max_std": statistics.stdev([s["full_max"] for s in a_seeds]) if len(a_seeds)>1 else 0,
        "n_seeds": len(a_seeds),
        "late_max_ci95": "±{:.4f}".format(1.96*statistics.stdev([s["late_max"] for s in a_seeds])/len(a_seeds)**0.5) if len(a_seeds)>1 else "N/A",
    }
    log(f"\nA组 {len(a_seeds)} 种子统计:")
    log(f"  late_max: {a_stat['late_max_mean']:.4f} ± {a_stat['late_max_std']:.4f} (CI95 {a_stat['late_max_ci95']})")
    log(f"  full_max: {a_stat['full_max_mean']:.4f} ± {a_stat['full_max_std']:.4f}")
    all_results["_5seed_summary"] = a_stat

# β扫描汇总
beta_results = {}
for b in [0.001, 0.01, 0.05]:
    k = f"scan_beta_{b}" if b != 0.001 else None
    if k and k in all_results:
        beta_results[str(b)] = all_results[k]["results"]["summary"]
if not beta_results:
    beta_results["0.001"] = a_stat  # A组用β=0.001

# latent扫描汇总
lat_results = {}
for l in [32, 64, 128]:
    if l == 64:
        lat_results["64"] = a_stat
    else:
        k = f"scan_latent_{l}"
        if k in all_results:
            lat_results[str(l)] = all_results[k]["results"]["summary"]

log(f"\nβ扫描: {beta_results}")
log(f"latent扫描: {lat_results}")

with open(os.path.join(RESULTS_DIR, "FORMAL_SUPPLEMENT.json"), "w") as f:
    json.dump({"a_5seed": a_stat, "beta_scan": beta_results, "latent_scan": lat_results, "all": all_results}, f, indent=2, default=str)
log("DONE")
