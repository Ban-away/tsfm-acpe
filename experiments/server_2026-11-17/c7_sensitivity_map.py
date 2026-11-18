# -*- coding: utf-8 -*-
"""C7 检测灵敏度地图（强度 x 类型 x 工况纯度）—— 零训练推理实验。

目的（回答审稿问题 3：可辨识性与适用范围）：
  不笼统声称"解决混合工况异常检测"，而是给出**检测能力边界**：
  在给定阈值 theta（val 健康窗 max 分数 P99）下，
  对 (异常类型, 注入强度, 工况背景) 三因素的检出率曲面，
  并报告 MDI@90 = 达到 90% 检出率所需的最小强度。

设计：
  强度 amp 以归一化空间 sigma 为单位，amp in {0.25,0.5,1,1.5,2,3,5}
  类型：
    shift  : 整窗 +amp  (单通道)
    drift  : 线性爬升，窗末达 +amp (单通道)
    step   : 末 12 点 +amp (单通道)
    shift3 : 3 个通道同时 +amp（模拟多传感器耦合故障）
  工况背景（train 分位 3x3 格，来自 bin_edges.json）：
    pure  : 窗内全部 timestep 落在同一格（J=0）
    mixed : 窗内跨 >=2 格（J>=1）
  每机组每层抽样 N_PER_CELL 窗，阈值按臂算。

判据（预注册）：
  MDI@90(mixed) - MDI@90(pure) <= 0.5 sigma  -> 混合工况下检测能力未实质退化
  否则报告退化幅度，并对其失效类型/强度给出"能力边界"表述。

用法:
  python c7_sensitivity_map.py --ckpt <path.pt> --out <json> [--smoke]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str,
                default="/root/autodl-tmp/logs_results/E3_工况处理四臂/ckpt/D_film_seed42_fixed99_ck.pt")
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c7_sensitivity_map.json")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--per-cell", type=int, default=600)
args = ap.parse_args()

SMOKE = args.smoke
if SMOKE:
    args.out = args.out.replace(".json", "_smoke.json")
    args.per_cell = 24

# ===== 冻结协议常量 =====
W = 60; STR = 60; LATENT = 64; N_W = 4; DROP = 0.2
PCT = 99.0
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
# 工况格边界（train 分位口径，见 bin_edges.json）
ALT_E = [19059.0, 26057.0]
MACH_E = [0.592640995979309, 0.6697530150413511]
AMPS = [0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
if SMOKE:
    AMPS = [1.0, 3.0]
TYPES = ["shift", "drift", "step", "shift3"]
STEP_LEN = 12

log(f"=== C7 灵敏度地图 (ckpt={os.path.basename(args.ckpt)}, smoke={SMOKE}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u)
    all_X.append(ud["X"]); all_W.append(ud["W"])
mx = np.concatenate(all_X).mean(0); sx = np.concatenate(all_X).std(0) + 1e-6
mw = np.concatenate(all_W).mean(0); sw = np.concatenate(all_W).std(0) + 1e-6

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
assert np.allclose(ck["norm"]["mx"], mx, atol=1e-3) and np.allclose(ck["norm"]["sx"], sx, rtol=1e-3), \
    "ckpt 归一化统计与重算值不一致，中止"
meta = ck["meta"]; assert meta["W"] == W and meta["n_sensors"] == N_CH
log(f"  归一化校验通过；meta: film={meta.get('use_film')} n_sensors={N_CH}")

class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))
    def inverse(self, x, loc_scale):
        return x

class UnifiedHead(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_vae, use_film, use_recon):
        super().__init__()
        enc_dim = ns * dm
        self.to_mu = nn.Linear(enc_dim, lat)
        self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon
    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        flat = pooled.reshape(B, -1)
        mu = self.to_mu(flat)
        z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        return xh, ctxs

log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval()
pipe.model.load_state_dict(ck["enc"], strict=True)
USE_FILM = bool(meta.get("use_film", True))
head = UnifiedHead(N_CH, 768, W, LATENT, N_W, DROP, use_vae=False,
                   use_film=USE_FILM, use_recon=True).cuda()
head.load_state_dict(ck["head"], strict=True)
head.eval()
log(f"  ckpt 加载成功（use_film={USE_FILM}）")

def scores_for(wins, conds):
    out = []
    with torch.no_grad():
        for bi in range(0, len(wins), args.batch):
            cb = wins[bi:bi + args.batch]; B = len(cb)
            ctxs = torch.tensor(np.stack(cb), dtype=torch.float32).cuda()
            cd = torch.tensor(np.stack(conds[bi:bi + args.batch]), dtype=torch.float32).cuda()
            context = ctxs.reshape(B * N_CH, W)
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH)
            h = pipe.model.encode(context=context, group_ids=gid)[0].last_hidden_state
            xh, target = head(h, cd, ctxs)
            sq = ((target - xh) ** 2).mean(dim=2)
            out.append(sq.max(dim=1).values.cpu().numpy())
    return np.concatenate(out)

# ===== theta：val 健康窗 P99 =====
val_wins, val_conds = [], []
for u in TU:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    cnt = 0
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            val_wins.append(((X[t - W + 1:t + 1] - mx) / sx).T)
            val_conds.append((Wm[t - W + 1:t + 1].mean(0) - mw) / sw)
            cnt += 1
    if SMOKE and cnt >= 24: break
theta = float(np.percentile(scores_for(val_wins, val_conds), PCT))
log(f"  theta(val P99) = {theta:.6f}  (val 窗 {len(val_wins)})")

# ===== 工况纯度分层 =====
def binkey(row):
    return (int(np.digitize([row[0]], ALT_E)[0]), int(np.digitize([row[1]], MACH_E)[0]))

# ===== 测试机组健康窗，按纯度分层抽样 =====
rng = np.random.default_rng(args.seed)
units = [11] if SMOKE else TEST
pool = {"pure": [], "mixed": []}          # 元素: (win, cond, unit)
for u in units:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    hw = wt[(wt + 1) < t_s]
    buck = {"pure": [], "mixed": []}
    for t in hw:
        wmw = Wm[t - W + 1:t + 1]
        J = len({binkey(r) for r in wmw}) - 1
        buck["pure" if J == 0 else "mixed"].append(t)
    for k in buck:
        idx = rng.permutation(len(buck[k]))[:args.per_cell]
        for i in idx:
            t = buck[k][i]
            pool[k].append((((X[t - W + 1:t + 1] - mx) / sx).T,
                            (Wm[t - W + 1:t + 1].mean(0) - mw) / sw, u))
    log(f"  unit {u}: 健康窗 {len(hw)} -> pure 可用 {len(buck['pure'])} / mixed 可用 {len(buck['mixed'])}")

for k in pool:
    log(f"  抽样 {k}: {len(pool[k])} 窗")

def inject(win, typ, chs, amp):
    w = win.copy()
    if typ == "shift":
        w[chs[0], :] += amp
    elif typ == "drift":
        w[chs[0], :] += amp * np.arange(W) / (W - 1)
    elif typ == "step":
        w[chs[0], W - STEP_LEN:] += amp
    elif typ == "shift3":
        for c in chs[:3]:
            w[c, :] += amp
    return w

results = {"theta": theta, "ckpt": args.ckpt, "use_film": USE_FILM, "smoke": SMOKE,
           "amps": AMPS, "types": TYPES, "step_len": STEP_LEN,
           "drift_def": "linear ramp, end value = amp",
           "bin_edges": {"alt": ALT_E, "Mach": MACH_E, "source": "train"},
           "per_cell": args.per_cell, "grid": {}}

clean = {}
for k in ("pure", "mixed"):
    if not pool[k]:
        continue
    wins = [w for w, _, _ in pool[k]]; conds = [c for _, c, _ in pool[k]]
    s = scores_for(wins, conds)
    clean[k] = {"n": len(wins), "fpr": float((s > theta).mean()),
                "mean": float(s.mean()), "p99": float(np.percentile(s, 99))}
    log(f"  clean[{k}] n={len(wins)} FPR={clean[k]['fpr']:.4f} mean={clean[k]['mean']:.5f}")
results["clean"] = clean

for typ in TYPES:
    for amp in AMPS:
        key = f"{typ}@{amp:g}"
        row = {}
        for k in ("pure", "mixed"):
            if not pool[k]:
                continue
            wins = [w for w, _, _ in pool[k]]; conds = [c for _, c, _ in pool[k]]
            inj = []
            for w in wins:
                nch = 3 if typ == "shift3" else 1
                chs = rng.choice(N_CH, size=nch, replace=False)
                inj.append(inject(w, typ, chs, amp))
            s = scores_for(inj, conds)
            det = float((s > theta).mean())
            row[k] = {"det_rate": det, "mean": float(s.mean()),
                      "uplift": float(s.mean() - clean[k]["mean"])}
        results["grid"][key] = row
        p = row.get("pure", {}).get("det_rate"); m = row.get("mixed", {}).get("det_rate")
        log(f"  {key:14s} pure={p if p is None else round(p,3)}  mixed={m if m is None else round(m,3)}")

# ===== per-channel（shift@3sigma，仅 pure 层）：与 C9 的可辨识度 I_c 对照 =====
# 目的：若某通道 I_c 低（偏移可被工况解释）却仍高检出，说明模型用的是时序/非线性信息，
#       I_c 只是线性下界；若 I_c 低且检出也低，则证实该通道处于可辨识性边界之外。
CH_AMP = 3.0
npch = min(200, args.per_cell) if not SMOKE else 8
per_ch = {}
for k in ("pure", "mixed"):
    if not pool[k]:
        continue
    sel_w = [w for w, _, _ in pool[k]][:npch]
    sel_c = [c for _, c, _ in pool[k]][:npch]
    pcr = {}
    for c in range(N_CH):
        s = scores_for([inject(w, "shift", [c], CH_AMP) for w in sel_w], sel_c)
        pcr[str(c)] = float((s > theta).mean())
    per_ch[k] = {"amp": CH_AMP, "n": len(sel_w), "det": pcr}
    log(f"  per-channel[{k}] n={len(sel_w)} det: " +
        " ".join(f"c{c}={pcr[str(c)]:.2f}" for c in range(N_CH)))
results["per_channel_shift3sigma"] = per_ch

# ===== MDI@90：达到 90% 检出率的最小强度（线性插值）=====
def mdi(curve, thresh=0.90):
    """curve: list of (amp, det) 按 amp 升序"""
    if not curve: return None
    if curve[0][1] >= thresh: return float(curve[0][0])
    for (a0, d0), (a1, d1) in zip(curve, curve[1:]):
        if d1 >= thresh and d1 > d0:
            return float(a0 + (thresh - d0) * (a1 - a0) / (d1 - d0))
    return None   # 未达 90%

mdi_tab = {}
for typ in TYPES:
    mdi_tab[typ] = {}
    for k in ("pure", "mixed"):
        curve = [(a, results["grid"][f"{typ}@{a:g}"][k]["det_rate"])
                 for a in AMPS if k in results["grid"][f"{typ}@{a:g}"]]
        mdi_tab[typ][k] = mdi(curve)
results["mdi90"] = mdi_tab
log("\nMDI@90 (sigma):")
for typ in TYPES:
    log(f"  {typ:8s} pure={mdi_tab[typ].get('pure')}  mixed={mdi_tab[typ].get('mixed')}")

# ===== 判读 =====
verdicts = {}
for typ in TYPES:
    mp, mm = mdi_tab[typ].get("pure"), mdi_tab[typ].get("mixed")
    if mp is None and mm is None:
        verdicts[typ] = "UNDETECTABLE_IN_RANGE: 7sigma 内未达 90%"
    elif mp is None or mm is None:
        verdicts[typ] = "ONE_SIDED: 仅一侧达标"
    elif mm - mp <= 0.5:
        verdicts[typ] = f"NO_DEGRADATION: mixed-pure={mm-mp:+.2f}sigma <= 0.5"
    else:
        verdicts[typ] = f"DEGRADED: mixed-pure={mm-mp:+.2f}sigma"
results["verdict"] = verdicts
for t, v in verdicts.items():
    log(f"  [{t}] {v}")

with open(args.out, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"结果: {args.out}")
log("Done.")
