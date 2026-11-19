# -*- coding: utf-8 -*-
"""
T3: 过渡占比-剂量曲线 (文档2 §4-T3) — 替换失效的"混合窗"分层变量
Phase 1: 重训DS02 D臂(seed=42, 与e3_four_arm.py --arm D完全同协议) — 重训AUC护栏(应≈0.92)
Phase 2: 测试机组纯正常窗两两拼接, 中间插入长度L的过渡(线性/余弦两种形状), 扫L
  - 近邻对(相邻3×3格) vs 远对(跨格)分层 —— d_w<0.05发现的真实DS02混合窗多为近邻切换
  - 剂量曲线: score vs L(=过渡占比L/60), Spearman单调性
  - 预注册: FAR对曲线单调(ρ>0.8)→过渡占比作分层变量; NEAR对平坦→解释DS02混合窗无害
数据集定位: DS02真实混合(近邻+短)→低占比; FD00x(逐周期阶跃,~3%)→低; E5(跨度中位42/60≈70%)→高
"""
import torch, torch.nn as nn, numpy as np, sys, os, time, json, random
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding='utf-8')
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
def log(m): print(m, flush=True)

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02_ORIG = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
OUT = "/root/autodl-tmp/logs_results"
EDGES = "/root/autodl-tmp/logs_results/bin_edges.json"
SEED = 42
W = 60; STR = 60; EP = 300; BS = 64; LATENT = 64; BETA = 0.001
WD = 0.001; LR_ENC = 1e-3; LR_HEAD = 5e-3; GRAD_CLIP = 1.0; LOSS_TYPE = "mae"; DROP = 0.2
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
N_PAIRS = 100
L_SWEEP = [1, 3, 5, 10, 20, 30, 45]

# === 数据加载(与e3完全一致) ===
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02_ORIG, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae=True, use_film=True, use_recon=True):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon
    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        g, b = self.film(cond).chunk(2, dim=-1)
        z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        return xh, ctxs, mu, lv

def load_data_split(W, STR, val_ratio=0.2):
    all_X = []; all_W = []; train_windows_all = []; val_windows = []
    for u in TU:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        all_X.append(X); all_W.append(Wm)
        wt = window_ends(X.shape[0], W, 1, STR)
        unit_windows = []
        for t in wt:
            if t + 1 < len(cyc) and cyc[t + 1] < 3:
                unit_windows.append((X[t - W + 1:t + 1], Wm[t - W + 1:t + 1].mean(0)))
        n_val = max(1, int(len(unit_windows) * val_ratio))
        val_windows.extend(unit_windows[:n_val]); train_windows_all.extend(unit_windows[n_val:])
    ax = np.concatenate(all_X); mx = ax.mean(0); sx = ax.std(0) + 1e-6
    aw = np.concatenate(all_W); mw = aw.mean(0); sw = aw.std(0) + 1e-6
    train_tensors = [(torch.tensor(((xw - mx) / sx).T, dtype=torch.float32),
                      torch.tensor((ww - mw) / sw, dtype=torch.float32)) for xw, ww in train_windows_all]
    val_tensors = [(torch.tensor(((xw - mx) / sx).T, dtype=torch.float32),
                    torch.tensor((ww - mw) / sw, dtype=torch.float32)) for xw, ww in val_windows]
    test_data = {}
    for u in TEST:
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        test_data[u] = {"X": X, "Wm": Wm, "cyc": cyc, "t_s": t_s,
                        "y": (wt + 1) >= t_s, "wt": wt}
    return train_tensors, val_tensors, mx, sx, mw, sw, test_data

log("=== Phase 1: 重训D臂(seed42, e3同协议) ===")
train_tensors, val_tensors, mx, sx, mw, sw, test_data = load_data_split(W, STR)
log(f"训练窗:{len(train_tensors)} 验证窗:{len(val_tensors)}")

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
torch.cuda.manual_seed_all(SEED)

log("加载 Chronos-2...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.train()

ud0 = adapter.load_unit(2)
ctx0 = torch.tensor(((ud0["X"][:W] - mx) / sx).T, dtype=torch.float32).cuda()
gid0 = torch.zeros(N_CH, dtype=torch.long).cuda()
with torch.enable_grad():
    h0 = pipe.model.encode(context=ctx0, group_ids=gid0)[0].last_hidden_state
N_S_actual, _, D_M = h0.shape
log(f"N_S={N_S_actual}, D_M={D_M}")

head = UnifiedHead(N_S_actual, D_M, W, LATENT, N_W, DROP).cuda()
opt = torch.optim.AdamW([{"params": pipe.model.parameters(), "lr": LR_ENC},
                         {"params": head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP)

t0 = time.time()
for ep in range(EP):
    perm = np.random.permutation(len(train_tensors))
    pipe.model.train(); head.train()
    for bi in range(0, len(perm), BS):
        idx = perm[bi:bi + BS]; B = len(idx)
        ctxs = torch.stack([train_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([train_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        with torch.enable_grad():
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target, mu, lv = head(h, conds, ctxs)
            r = nn.functional.l1_loss(xh, target, reduction='none').sum(dim=(1, 2)).mean()
            kl = -0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(dim=1).mean()
            loss = r + BETA * kl
            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(); continue
            opt.zero_grad(); loss.backward()
            if any(p.grad is not None and torch.isnan(p.grad).any() for p in pipe.model.parameters()):
                opt.zero_grad(); continue
            torch.nn.utils.clip_grad_norm_(pipe.model.parameters(), GRAD_CLIP); opt.step()
    sch.step(); torch.cuda.empty_cache()
    if (ep + 1) % 50 == 0:
        log(f"Ep {ep+1}: loss={loss.item():.4f} ({time.time()-t0:.0f}s)")

pipe.model.eval(); head.eval()

def batch_score(win_list, cond_list):
    """win: (ns, W)归一化tensor; cond: (4,)归一化tensor; 返回max口径分数"""
    outs = []
    with torch.no_grad():
        for bi in range(0, len(win_list), 32):
            wb = win_list[bi:bi + 32]; cb = cond_list[bi:bi + 32]; B = len(wb)
            ctxs = torch.stack(wb).cuda()
            conds = torch.stack(cb).cuda()
            context = ctxs.reshape(B * N_S_actual, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target, _, _ = head(h, conds, ctxs)
            sq = (target - xh) ** 2
            outs.append(sq.cpu().numpy())
    sq = np.concatenate(outs)
    return sq.mean(axis=2).max(axis=1)  # max口径(与e3 raw_scores一致)

# === 护栏: 重训D臂的测试AUC(应≈0.92) ===
log("\n=== 护栏: 重训D臂测试AUC ===")
all_y = []; all_s = []
for u in TEST:
    td = test_data[u]; X, Wm, wt = td["X"], td["Wm"], td["wt"]
    wins = [torch.tensor(((X[t - W + 1:t + 1] - mx) / sx).T, dtype=torch.float32) for t in wt]
    conds = [torch.tensor((Wm[t - W + 1:t + 1].mean(0) - mw) / sw, dtype=torch.float32) for t in wt]
    sc = batch_score(wins, conds)
    all_s.append(sc); all_y.append(td["y"])
all_y = np.concatenate(all_y); all_s = np.nan_to_num(np.concatenate(all_s))
auc_guard = roc_auc_score(all_y, all_s)
log(f"重训D臂 AUC={auc_guard:.4f} (e3_D_film 5种子0.9221±0.0083; 偏离>0.03则T3曲线无效)")
guard_ok = abs(auc_guard - 0.9221) < 0.03

# 验证集阈值(P99, a-priori)
val_sq_list = []
with torch.no_grad():
    for bi in range(0, len(val_tensors), 32):
        idx = list(range(bi, min(bi + 32, len(val_tensors)))); B = len(idx)
        ctxs = torch.stack([val_tensors[i][0] for i in idx]).cuda()
        conds = torch.stack([val_tensors[i][1] for i in idx]).cuda()
        context = ctxs.reshape(B * N_S_actual, W)
        gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S_actual)
        h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
        xh, target, _, _ = head(h, conds, ctxs)
        val_sq_list.append(((target - xh) ** 2).cpu().numpy())
val_sq = np.nan_to_num(np.concatenate(val_sq_list))
val_scores = val_sq.mean(axis=2).max(axis=1)
theta = float(np.percentile(val_scores, 99))
log(f"θ(val P99)={theta:.5f}")

# === Phase 2: 合成过渡窗 ===
log("\n=== Phase 2: 合成过渡剂量曲线 ===")
ej = json.load(open(EDGES, encoding='utf-8'))
alt_e, mach_e = ej['edges']['alt'], ej['edges']['Mach']

# 收集各测试机组的纯正常窗(按cell分组)
rng = np.random.RandomState(SEED)
cell_windows = {}  # (unit, cell) -> list of (Xwin, Wmean_raw)
for u in TEST:
    td = test_data[u]; X, Wm, wt, t_s = td["X"], td["Wm"], td["wt"], td["t_s"]
    for t in wt:
        if (t + 1) >= t_s:  # 只要正常窗
            continue
        wW = Wm[t - W + 1:t + 1]
        code_seq = np.digitize(wW[:, 0], alt_e).astype(int) * 3 + np.digitize(wW[:, 1], mach_e)
        if (np.diff(code_seq) != 0).any():
            continue  # 纯窗
        cell = int(code_seq[0])
        cell_windows.setdefault((u, cell), []).append((X[t - W + 1:t + 1], wW.mean(0)))

log(f"纯正常窗池: {[(k, len(v)) for k, v in cell_windows.items()]}")

def cell_dist(c1, c2):
    a1, m1 = divmod(c1, 3); a2, m2 = divmod(c2, 3)
    return abs(a1 - a2) + abs(m1 - m2)

# 合成: X切片(W, ns)与段条件均值成对处理
def build_synth(unit_pool_A, unit_pool_B, L, shape, n):
    """从两组(纯窗池)采样n对, 返回synth窗口列表+条件列表+基线对"""
    synths, conds, baselines = [], [], []
    for _ in range(n):
        xa, wa = unit_pool_A[rng.randint(len(unit_pool_A))]
        xb, wb = unit_pool_B[rng.randint(len(unit_pool_B))]
        left_len = (W - L) // 2; right_len = (W - L) - left_len
        xL, xR = xa[:left_len], xb[W - right_len:]
        a_ext = xa[left_len:left_len + L]; b_ext = xb[W - right_len - L:W - right_len]
        if shape == 'linear':
            s = np.linspace(0, 1, L, endpoint=False)
        else:
            s = 0.5 * (1 - np.cos(np.pi * np.linspace(0, 1, L, endpoint=False)))
        blend_x = (1 - s)[:, None] * a_ext + s[:, None] * b_ext
        synth_x = np.concatenate([xL, blend_x, xR], axis=0)  # (60, ns)
        # 条件序列: 同样混合Wm(取两段的原始Wm切片)
        wa_ext = np.tile(wa, (W, 1))  # 纯窗内条件近常数, 用段均值展开
        wb_ext = np.tile(wb, (W, 1))
        # 逐样本混合权重: 前left_len用A, 过渡段用s, 后right_len用B
        s_full = np.concatenate([np.zeros(left_len), s, np.ones(right_len)])[:W]
        if len(s_full) < W:
            s_full = np.concatenate([s_full, np.ones(W - len(s_full))])
        w_seq = (1 - s_full)[:, None] * wa_ext + s_full[:, None] * wb_ext
        cond_raw = w_seq.mean(0)
        synths.append(torch.tensor(((synth_x - mx) / sx).T, dtype=torch.float32))
        conds.append(torch.tensor((cond_raw - mw) / sw, dtype=torch.float32))
        baselines.append((xa, wa, xb, wb))
    return synths, conds, baselines

curve = {}
from scipy import stats as st
for u in TEST:
    cells_u = [c for (uu, c) in cell_windows if uu == u]
    if len(cells_u) < 2:
        log(f"u{u}: 纯窗池不足2个cell, 跳过")
        continue
    # 近邻对/远对
    near_pairs = [(a, b) for a in cells_u for b in cells_u if a < b and cell_dist(a, b) == 1]
    far_pairs = [(a, b) for a in cells_u for b in cells_u if a < b and cell_dist(a, b) >= 2]
    for cls, pairs in [('near', near_pairs), ('far', far_pairs)]:
        if not pairs:
            continue
        ca, cb = pairs[rng.randint(len(pairs))]
        poolA = cell_windows[(u, ca)]; poolB = cell_windows[(u, cb)]
        for L in L_SWEEP:
            for shape in ['linear', 'cosine']:
                synths, conds, baselines = build_synth(poolA, poolB, L, shape, N_PAIRS)
                sc = batch_score(synths, conds)
                # 基线: 纯A/纯B窗分数
                bA = batch_score([torch.tensor(((xa - mx) / sx).T, dtype=torch.float32) for xa, wa, xb, wb in baselines],
                                 [torch.tensor((wa - mw) / sw, dtype=torch.float32) for xa, wa, xb, wb in baselines])
                bB = batch_score([torch.tensor(((xb - mx) / sx).T, dtype=torch.float32) for xa, wa, xb, wb in baselines],
                                 [torch.tensor((wb - mw) / sw, dtype=torch.float32) for xa, wa, xb, wb in baselines])
                base = (bA + bB) / 2
                key = f'u{u}|{cls}|L{L}|{shape}'
                curve[key] = dict(
                    n=len(sc), mean_score=float(np.mean(sc)), score_p50=float(np.median(sc)),
                    base_mean=float(np.mean(base)), ratio=float(np.mean(sc) / (np.mean(base) + 1e-12)),
                    frac_above_theta=float(np.mean(sc > theta)),
                    cond_dist=int(cell_dist(ca, cb)), cells=[int(ca), int(cb)],
                )
        log(f"u{u} {cls}(cells {ca},{cb} dist={cell_dist(ca,cb)}): 完成{len(L_SWEEP)}×2配置")

# 汇总曲线(跨机组平均)
from collections import defaultdict
agg = defaultdict(list)
for k, v in curve.items():
    uu, cls, Ls, shape = k.split('|')
    agg[(cls, int(Ls[1:]), shape)].append(v['ratio'])
summary_curve = {}
for (cls, L, shape), ratios in sorted(agg.items()):
    summary_curve[f'{cls}|L{L}|{shape}'] = round(float(np.mean(ratios)), 4)

# Spearman单调性(按类, 每L用跨机组平均ratio)
for cls in ['near', 'far']:
    for shape in ['linear', 'cosine']:
        xs = [L for (c, L, s) in agg if c == cls and s == shape]
        ys = [np.mean(agg[(cls, L, shape)]) for L in sorted(xs)]
        if len(xs) >= 4:
            rho, p = st.spearmanr(sorted(xs), ys)
            log(f'单调性 {cls}/{shape}: Spearman ρ={rho:.3f} (p={p:.4f})')
            curve.setdefault('_spearman', {})[f'{cls}|{shape}'] = dict(rho=float(rho), p=float(p), x=sorted(xs), y=[round(y, 3) for y in ys])

verdict_spearman = curve.get('_spearman', {})
far_lin = verdict_spearman.get('far|linear', {})
monotonic_far = far_lin.get('rho', 0) > 0.8

out = {
    'experiment': 'T3: 过渡占比-剂量曲线(D臂重训seed42 + 合成过渡窗)',
    'guard': {'retrained_D_auc': round(float(auc_guard), 4), 'guard_ok': bool(guard_ok),
              'reference': 'e3_D_film 0.9221±0.0083', 'theta_p99': theta},
    'design': {'L_sweep': L_SWEEP, 'W': W, 'n_pairs': N_PAIRS, 'shapes': ['linear', 'cosine'],
               'near': '相邻3×3格(dist=1)', 'far': '跨格(dist>=2)',
               'normal_windows_only': True, 'within_unit_pairs': True},
    'curve_detail': curve,
    'summary_curve_mean_ratio': summary_curve,
    'spearman': verdict_spearman,
    'pre_registered': ('FAR对单调(ρ>0.8)→过渡占比作分层变量; NEAR对平坦→解释DS02真实混合窗(近邻+短)无害' if True else ''),
    'dataset_placement': {'DS02': '近邻+短过渡(d_w<0.05占64.5%)→低有效占比',
                           'FD00x': '逐周期阶跃, 过渡占比~3%',
                           'E5': '跨度中位42样本/60≈70%→高占比'},
    'verdict': f"FAR{'单调' if monotonic_far else '不单调'}(ρ={far_lin.get('rho', float('nan')):.3f})",
}
json.dump(out, open(f'{OUT}/t3_transition_curve.json', 'w', encoding='utf-8'),
          indent=2, ensure_ascii=False, default=float)
log(f"\n汇总曲线(mean ratio): {json.dumps(summary_curve, indent=1)}")
log(f"verdict: {out['verdict']}")
log("DONE")
