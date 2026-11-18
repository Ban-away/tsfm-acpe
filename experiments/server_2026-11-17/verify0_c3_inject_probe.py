# -*- coding: utf-8 -*-
"""C3 稳态偏移注入探针 —— 用 D42 checkpoint（fixed99 口径）做零训练推理实验。

预注册协议（任务计划列表 §6.3 C3 / 补充实验协议 §12 同族注入参数）：
  检验"重构式方法对稳态偏移是否失明"：向测试机组健康（稳态）窗注入三类偏移，
  用固定阈值 θ（val 健康窗 max 分数 P99，确定性 mu 推理）判定检出率。
  注入类型（单通道，σ=归一化空间单位）：
    shift : 整窗 +3σ
    drift : 逐点斜率 σ/8（窗内累计 0→7.4σ）
    step  : 末 12 点 +3σ
  判读：
    shift/step 检出率 < 50%  → 稳态偏移盲区成立（第 6 章写"盲区+探针"）
    检出率 >= 80%            → 重构对稳态偏移敏感（第 6 章写"全面适用"需谨慎限定）
    其余                      → 部分敏感，按类型分别报告

用法:
  python verify0_c3_inject_probe.py --ckpt <path.pt> --out <json> [--smoke]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, time, json, random, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str,
                default="/root/autodl-tmp/logs_results/E3_工况处理四臂/ckpt/D_film_seed42_fixed99_ck.pt")
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c3_inject_probe.json")
ap.add_argument("--smoke", action="store_true", help="冒烟验证：单机组、限量窗、单注入类型")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

SMOKE = args.smoke
if SMOKE:
    args.out = args.out.replace(".json", "_smoke.json")

# ===== 冻结协议常量（与 fixed99 主实验完全一致）=====
W = 60; STR = 60; LATENT = 64; N_W = 4; DROP = 0.2
PCT = 99.0
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
INJ_AMP = {"shift_amp": 3.0, "drift_slope": 3.0 / 8.0, "step_amp": 3.0, "step_len": 12}

log(f"=== C3 注入探针 (ckpt={os.path.basename(args.ckpt)}, smoke={SMOKE}) ===")

# ===== 数据加载（与 verify0_condnorm_ds02_fixed.py 逐行同源）=====
from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0])
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

# 确定性重算归一化统计（训练代码同路径，无随机性）
all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u)
    all_X.append(ud["X"]); all_W.append(ud["W"])
mx = np.concatenate(all_X).mean(0); sx = np.concatenate(all_X).std(0) + 1e-6
mw = np.concatenate(all_W).mean(0); sw = np.concatenate(all_W).std(0) + 1e-6

# ===== checkpoint 加载 =====
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
assert np.allclose(ck["norm"]["mx"], mx, atol=1e-3) and np.allclose(ck["norm"]["sx"], sx, rtol=1e-3), \
    "ckpt 归一化统计与重算值不一致，中止"
log(f"  归一化统计校验通过（ckpt 与重算 mx/sx 一致）")
meta = ck["meta"]; assert meta["W"] == W and meta["n_sensors"] == N_CH

# ===== 模型重建 =====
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
        mu = self.to_mu(flat); lv = self.to_logvar(flat)
        z = mu  # 探针用确定性 mu（无采样噪声），θ 与注入分数同口径
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        return xh, ctxs  # use_recon=True: target=ctxs

log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval()
miss = pipe.model.load_state_dict(ck["enc"], strict=True)
head = UnifiedHead(N_CH, 768, W, LATENT, N_W, DROP, use_vae=False, use_film=True, use_recon=True).cuda()
head.load_state_dict(ck["head"], strict=True)
head.eval()
log(f"  checkpoint 加载成功（enc+head，严格模式）")

# ===== 推理批函数 =====
def scores_for(wins, conds):
    """wins: list of (N_S, W) ndarray (已归一化); conds: list of (N_W,) ndarray → max 分数 ndarray"""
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
            sq = ((target - xh) ** 2).mean(dim=2)      # (B, N_S)
            out.append(sq.max(dim=1).values.cpu().numpy())  # max 分数
    return np.concatenate(out)

# ===== θ：val 健康窗 max 分数 P99（确定性口径）=====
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
log(f"  θ(val P99, mu 确定性口径) = {theta:.6f}  (val 窗 {len(val_wins)})")

# ===== 测试机组健康窗 + 注入 =====
rng = np.random.default_rng(args.seed)
types = ["shift"] if SMOKE else ["shift", "drift", "step"]
units = [11] if SMOKE else TEST
MAXW = 16 if SMOKE else None

def inject(win, typ, ch):
    w = win.copy()
    if typ == "shift":
        w[ch, :] += INJ_AMP["shift_amp"]
    elif typ == "drift":
        w[ch, :] += INJ_AMP["drift_slope"] * np.arange(W)
    elif typ == "step":
        w[ch, W - INJ_AMP["step_len"]:] += INJ_AMP["step_amp"]
    return w

results = {"theta": theta, "theta_source": "val_P99_mu_deterministic", "ckpt": args.ckpt,
           "inj_params": INJ_AMP, "smoke": SMOKE, "types": {}, "config": {"W": W, "STR": STR, "N_S": N_CH}}
for typ in types:
    det_all, rec_per_unit = [], {}
    for u in units:
        td_X, td_Wm = None, None
        ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
        lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
        wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
        y = (wt + 1) >= t_s
        hw = wt[~y]                                   # 健康窗
        if MAXW: hw = hw[:MAXW]
        wins = [((X[t - W + 1:t + 1] - mx) / sx).T for t in hw]
        conds = [(Wm[t - W + 1:t + 1].mean(0) - mw) / sw for t in hw]
        chs = rng.integers(0, N_CH, size=len(hw))     # 每窗注入 1 个随机通道
        s_clean = scores_for(wins, conds)
        s_inj = scores_for([inject(w, typ, c) for w, c in zip(wins, chs)], conds)
        det = float((s_inj > theta).mean()); fpr = float((s_clean > theta).mean())
        rec_per_unit[str(u)] = {"n": len(hw), "det_rate": det, "clean_fpr": fpr,
                                "mean_score_clean": float(s_clean.mean()),
                                "mean_score_inj": float(s_inj.mean()),
                                "uplift": float(s_inj.mean() - s_clean.mean())}
        det_all.append((s_inj > theta))
        log(f"  [{typ}] unit {u}: n={len(hw)} det={det:.3f} cleanFPR={fpr:.3f} uplift={s_inj.mean()-s_clean.mean():.4f}")
    alldet = np.concatenate(det_all)
    rate = float(alldet.mean())
    results["types"][typ] = {"det_rate": rate, "n_total": int(len(alldet)), "per_unit": rec_per_unit}

# ===== 判读（预注册）=====
r_shift = results["types"].get("shift", {}).get("det_rate")
r_step = results["types"].get("step", {}).get("det_rate")
if r_shift is not None and r_step is not None and (r_shift < 0.5 or r_step < 0.5):
    verdict = "BLIND: 稳态偏移盲区成立（shift/step 检出率 <50%）→ 第 6 章写盲区+探针"
elif r_shift is not None and r_shift >= 0.8 and (r_step is None or r_step >= 0.8):
    verdict = "SENSITIVE: 重构对稳态偏移敏感（检出率 >=80%）"
else:
    verdict = "PARTIAL: 部分类型敏感，按类型分别报告"
results["verdict"] = verdict
log(f"\n判读: {verdict}")

with open(args.out, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"结果: {args.out}")
log("Done.")
