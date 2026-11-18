#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E4 条件时间错位实验（零训练推理，对应 ChatGPT 评审 E4）

问题：模型究竟有没有利用「条件与响应之间的时间对应关系」？
做法：保持观测窗 x 不动，把条件窗整体平移 d 个窗（d*W 个 timestep），
      看检测性能是否在 d=0 处最优、并随 |d| 单调下降。

判据（预注册）：
  (a) |AUC(d) - AUC(0)| < 0.005 对所有 d 成立  -> 条件通路对时机不敏感（窗级池化 FiLM 的预期结果）
  (b) AUC(0) 最优且 AUC(|d|=3) - AUC(0) <= -0.02 -> 模型利用了条件-响应的时机关联
  (c) 中间态：报告曲线，不下二元结论

附注（结构事实，必须写进论文）：
  现有 D 臂的 cond = 窗内 W 的**均值**（4 维），窗内平移是数学恒等变换，
  因此 E4 只能在**窗粒度**上做。真正的"逐时刻/逐 patch"条件化由 C12 next_ps 承担。

用法：
  python e4_cond_shift.py --ckpt <pt> --tag D_seed42 [--smoke] [--max-d 4]
"""
import torch, torch.nn as nn, numpy as np, sys, io, os, json, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")


def log(m): print(m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=str,
                default="/root/autodl-tmp/logs_results/E3_工况处理四臂/ckpt/D_film_seed42_fixed99_ck.pt")
ap.add_argument("--out", type=str, default="")
ap.add_argument("--tag", type=str, default="D_seed42")
ap.add_argument("--max-d", type=int, default=4, help="平移窗口数上限（1 窗 = W = 60 timestep）")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()
SMOKE = args.smoke
OUT = args.out or f"/root/autodl-tmp/logs_results/e4_cond_shift_{args.tag}.json"
if SMOKE:
    OUT = OUT.replace(".json", "_smoke.json")

W = 60; STR = 60; LATENT = 64; N_W = 4; DROP = 0.2; PCT = 99.0
TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
log(f"=== E4 条件时间错位 (tag={args.tag}, smoke={SMOKE}, max_d={args.max_d}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
X_names = list(adapter.var_names()[0]); N_CH = len(X_names)
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

all_X, all_W = [], []
for u in TU:
    ud = adapter.load_unit(u); all_X.append(ud["X"]); all_W.append(ud["W"])
mx = np.concatenate(all_X).mean(0); sx = np.concatenate(all_X).std(0) + 1e-6
mw = np.concatenate(all_W).mean(0); sw = np.concatenate(all_W).std(0) + 1e-6

ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
assert np.allclose(ck["norm"]["mx"], mx, atol=1e-3), "归一化统计与 ckpt 不一致"
meta = ck["meta"]; assert meta["W"] == W and meta["n_sensors"] == N_CH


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
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim); self.recon = nn.Linear(dm, win)
        self.ns = ns; self.dm = dm
        self.use_vae = use_vae; self.use_film = use_film; self.use_recon = use_recon

    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        mu = self.to_mu(pooled.reshape(B, -1))
        z = mu
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(h_dec), ctxs


log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.eval(); pipe.model.load_state_dict(ck["enc"], strict=True)
USE_FILM = bool(meta.get("use_film", True))
head = UnifiedHead(N_CH, 768, W, LATENT, N_W, DROP, False, USE_FILM, True).cuda()
head.load_state_dict(ck["head"], strict=True); head.eval()
log(f"  ckpt OK (use_film={USE_FILM})")


def scores_for(wins, conds, keep_recon=0):
    out = []; rec = []
    with torch.no_grad():
        for bi in range(0, len(wins), args.batch):
            cb = wins[bi:bi + args.batch]; B = len(cb)
            ctxs = torch.tensor(np.stack(cb), dtype=torch.float32).cuda()
            cd = torch.tensor(np.stack(conds[bi:bi + args.batch]), dtype=torch.float32).cuda()
            h = pipe.model.encode(context=ctxs.reshape(B * N_CH, W),
                                  group_ids=torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH))[0].last_hidden_state
            xh, tg = head(h, cd, ctxs)
            out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
            if keep_recon and len(rec) * args.batch < keep_recon:
                rec.append(xh.detach().cpu().numpy())
    s = np.concatenate(out)
    if keep_recon:
        return s, (np.concatenate(rec)[:keep_recon] if rec else None)
    return s


# ===== theta：训练机组 val 健康窗 P99 =====
val_wins, val_conds = [], []
for u in TU:
    ud = adapter.load_unit(u); Xd, Wd, cyc = ud["X"], ud["W"], ud["cyc"]
    for t in window_ends(Xd.shape[0], W, 1, STR):
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            val_wins.append(((Xd[t - W + 1:t + 1] - mx) / sx).T)
            val_conds.append((Wd[t - W + 1:t + 1].mean(0) - mw) / sw)
    if SMOKE and len(val_wins) > 400:
        break
theta = float(np.percentile(scores_for(val_wins, val_conds), PCT))
log(f"  theta(val P99)={theta:.6f}  n_val={len(val_wins)}")


# ===== 测试窗（x 固定，cond 按 d 平移）=====
def auroc(s, y):
    y = np.asarray(y).astype(bool); s = np.asarray(s)
    n1 = y.sum(); n0 = (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


D_LIST = [0] + [d for k in range(1, args.max_d + 1) for d in (-k, k)]
rows = []
for u in ([11] if SMOKE else TEST):
    ud = adapter.load_unit(u); Xd, Wd = ud["X"], ud["W"]
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    wt = np.array([t for t in window_ends(Xd.shape[0], W, 1, STR) if t >= W])
    y = (wt + 1) >= t_s
    yl = (wt + 1) >= (t_s + 0.5 * (len(Xd) - t_s))
    if SMOKE:
        wt, y, yl = wt[::6], y[::6], yl[::6]
    wins = [((Xd[t - W + 1:t + 1] - mx) / sx).T for t in wt]
    base = [((Wd[t - W + 1:t + 1].mean(0) - mw) / sw) for t in wt]
    s0, rec0 = scores_for(wins, base, keep_recon=200)
    for d in D_LIST:
        if d == 0:
            conds = base
        else:
            conds = []
            for t in wt:
                t2 = t + d * W
                t2 = min(max(t2, W - 1), Xd.shape[0] - 1)
                conds.append((Wd[t2 - W + 1:t2 + 1].mean(0) - mw) / sw)
        if d == 0:
            s, drec = s0, 0.0
        else:
            s, rec = scores_for(wins, conds, keep_recon=200)
            # 重构偏移诊断：条件错位使 x̂ 移动多少（以通道自身 sd 为单位）
            drec = float(np.abs(rec - rec0[:len(rec)]).mean()) if rec is not None else float("nan")
            s = s
        rows.append({
            "unit": u, "d": d, "n": len(wt),
            "auc": auroc(s, y), "auc_late": auroc(s, yl),
            "det": float((s > theta).mean()), "fpr": float((s[~y] > theta).mean()) if (~y).any() else float("nan"),
            "score_mean": float(s.mean()),
            "delta_score": float(np.abs(s - s0).mean()),      # 与 d=0 的分数差（诊断用）
            "rel_change": float(np.abs(s - s0).mean() / (np.abs(s0).mean() + 1e-12)),
            "recon_shift_sd": drec,
        })
    if SMOKE:
        break

# ===== 汇总 =====
agg = {}
for d in D_LIST:
    rs = [r for r in rows if r["d"] == d]
    agg[str(d)] = {
        "auc": float(np.nanmean([r["auc"] for r in rs])),
        "auc_late": float(np.nanmean([r["auc_late"] for r in rs])),
        "det": float(np.nanmean([r["det"] for r in rs])),
        "fpr": float(np.nanmean([r["fpr"] for r in rs])),
        "rel_change": float(np.nanmean([r["rel_change"] for r in rs])),
        "recon_shift_sd": float(np.nanmean([r["recon_shift_sd"] for r in rs])),
    }
log("\n  d(windows)   AUC     AUC_late   det@theta   FPR@theta   relΔscore")
for d in D_LIST:
    a = agg[str(d)]
    log(f"   {d:+3d}        {a['auc']:.4f}  {a['auc_late']:.4f}   {a['det']:.4f}    {a['fpr']:.4f}    {a['rel_change']*100:7.2f}%   x̂偏移={a['recon_shift_sd']:.3f}sd")

base_auc = agg["0"]["auc"]
dmax = max(abs(d) for d in D_LIST)
worst = min(agg[str(d)]["auc"] for d in D_LIST)
drop = base_auc - agg[str(dmax)]["auc"]
flat = all(abs(agg[str(d)]["auc"] - base_auc) < 0.005 for d in D_LIST)

if flat:
    verdict = "TIME_INSENSITIVE: 所有错位下 AUC 变化 <0.005 -> 条件通路对条件-响应的时机关联不敏感（窗级池化 FiLM 的预期）"
elif drop > 0.02 and agg["0"]["auc"] == max(agg[str(d)]["auc"] for d in D_LIST):
    verdict = "TIME_SENSITIVE: d=0 最优且远端衰减 >0.02 -> 模型利用了条件的时机信息"
else:
    verdict = f"PARTIAL: d=0 AUC={base_auc:.4f}, 最大偏移 d={dmax} 处 drop={drop:+.4f}，曲线非单调或无峰"

res = {"ckpt": args.ckpt, "tag": args.tag, "theta": theta, "W": W, "max_d": args.max_d,
       "agg": agg, "rows": rows, "verdict": verdict}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
log(f"\n[判读] {verdict}\n[done] -> {OUT}")
