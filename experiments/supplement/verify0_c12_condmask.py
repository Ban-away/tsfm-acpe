# -*- coding: utf-8 -*-
"""verify0_c12_condmask.py — C12 条件遮蔽 ΔAUC（纯前向，零训练）

背景：C12 的 gain_ratio 在**同脚本内**已无判别力（self 0.9573 / next 0.9667 /
next_ps 0.9656，差 <1pp，且 self 结构上含 cond 于输入端）→ 判据 gain_ratio>=0.30
无法证明"条件短路被切断"。本脚本改用**因果指标**：遮蔽 cond 后的性能落差。

三种 cond 条件（同一 ck、同一批窗、同一阈值口径）：
  true    原 cond（应复现 c12_*.json 的 AUC，作自检）
  zero    cond 置 0（= 训练归一化空间的均值条件）
  shuf    cond 在**窗间随机置换**（保留边缘分布、破坏与 x 的对应）

输出：ΔAUC_zero = AUC_true − AUC_zero、ΔAUC_shuf、以及 FPR/F1 变化。
判据（预注册）：ΔAUC_zero >= 0.02（且 shuf 同向）→ 条件通路对检测有实质贡献；
              < 0.005 → 条件通路在检测上可被忽略（短路未被打破）。

用法：
  python verify0_c12_condmask.py --ck .../c12_next_ps_s42_ck.pt --out .../verify0_c12_condmask_s42.json
"""
import os, sys, io, json, time, argparse, random
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
import torch.nn as nn


def log(m): print(m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--ck", type=str, required=True)
ap.add_argument("--out", type=str, default="")
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()

MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
OUT = args.out or args.ck.replace("_ck.pt", "_condmask.json")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter
from tsfm_acpe.data.labels import build_or_load, label_row
from tsfm_acpe.data.windowing import window_ends
from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm

ck = torch.load(args.ck, map_location="cpu", weights_only=False)
W = int(ck["meta"]["W"]); MODE = ck["meta"]["mode"]; LATENT = int(ck["meta"].get("latent", 64))
norm = ck["norm"]; mx, sx, mw, sw = (np.asarray(norm[k]) for k in ("mx", "sx", "mw", "sw"))
log(f"ck={os.path.basename(args.ck)} mode={MODE} W={W} latent={LATENT}")

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
N_CH = len(adapter.var_names()[0]); N_W = 4
labels_df, _ = build_or_load(adapter, "/root/autodl-tmp/code/runs/cache")

TU = [2, 5, 10, 16, 18]; TEST = [11, 14, 15, 20]; STR = 60

val_w = []
for u in TU:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = window_ends(X.shape[0], W, 1, STR)
    uw = []
    for t in wt:
        if t + 1 < len(cyc) and cyc[t + 1] < 3:
            uw.append((((X[t - W + 1:t + 1] - mx) / sx).T, (Wm[t - W + 1:t + 1] - mw) / sw))
    n_val = max(1, int(len(uw) * 0.2))
    val_w.extend(uw[:n_val])

test_data = {}
for u in TEST:
    ud = adapter.load_unit(u); X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    wt = np.array([t for t in window_ends(X.shape[0], W, 1, STR) if t >= W])
    lab = label_row(labels_df, u); t_s = int(lab.t_s_row) - ud["first_row"]
    test_data[u] = {"X": X, "Wm": Wm, "wt": wt, "y": (wt + 1) >= t_s,
                    "yl": (wt + 1) >= (t_s + 0.5 * (len(X) - t_s))}
log(f"验证窗 {len(val_w)}，测试机组 {TEST}")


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
        z = mu if not self.use_vae else mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        if self.use_film:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        h_dec = self.from_latent(z).reshape(B, self.ns, self.dm)
        xh = self.recon(h_dec)
        if self.use_recon:
            target = ctxs
        else:
            target = torch.zeros_like(ctxs); target[:, :, :-1] = ctxs[:, :, 1:]; target[:, :, -1] = ctxs[:, :, -1]
        return xh, target


class UnifiedHeadPS(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, T=4):
        super().__init__()
        enc_dim = ns * dm
        self.T = T; self.wpt = win // T
        self.to_mu = nn.Linear(enc_dim, lat); self.to_logvar = nn.Linear(enc_dim, lat)
        self.film = nn.Linear(cond_dim, lat * 2)
        self.from_latent = nn.Linear(lat, enc_dim)
        self.recon_ps = nn.Linear(enc_dim, ns * self.wpt)
        self.ns = ns; self.dm = dm; self.win = win; self.lat = lat
    def forward(self, h, cond_seq, ctxs):
        B = h.shape[0] // self.ns
        T = h.shape[1] - 2
        hs = h[:, :-2, :].reshape(B, self.ns, T, self.dm).permute(0, 2, 1, 3).reshape(B, T, self.ns * self.dm)
        mu = self.to_mu(hs); lv = self.to_logvar(hs)
        z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
        cs = cond_seq.reshape(B, T, self.wpt, -1).mean(dim=2)
        g, b = self.film(cs).chunk(2, dim=-1)
        z = z * (1 + g) + b
        h_dec = self.from_latent(z)
        seg = self.recon_ps(h_dec)
        xh = seg.reshape(B, T, self.ns, self.wpt).permute(0, 2, 1, 3).reshape(B, self.ns, self.win)
        target = torch.zeros_like(ctxs); target[:, :, :-1] = ctxs[:, :, 1:]; target[:, :, -1] = ctxs[:, :, -1]
        return xh, target


pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(ck["enc"]); pipe.model.eval()

with torch.no_grad():
    probe = torch.tensor(((adapter.load_unit(2)["X"][:W] - mx) / sx).T, dtype=torch.float32).cuda()
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(N_CH, dtype=torch.long).cuda())[0].last_hidden_state
N_S, _, D_M = h0.shape
T_TOK = int(h0.shape[1]) - 2
if MODE == "next_ps":
    head = UnifiedHeadPS(N_S, D_M, W, LATENT, N_W, 0.2, T=T_TOK).cuda()
    cond_of = lambda cs: cs
else:
    head = UnifiedHead(N_S, D_M, W, LATENT, N_W, 0.2, use_vae=True, use_film=True,
                       use_recon=(MODE == "self")).cuda()
    cond_of = lambda cs: cs.mean(dim=1)
head.load_state_dict(ck["head"]); head.eval()
log(f"  encode OK: N_S={N_S} D_M={D_M} T={T_TOK}")


def sq_batch(items, cond_mode, perm=None):
    """items: list of (x(W,ns), c(W,4))；cond_mode in {true, zero, shuf}
    perm: 长度 == len(items) 的置换（先整体置换 cond，再按批切）"""
    cs_all = np.stack([c for _, c in items])
    if cond_mode == "zero":
        cs_all = np.zeros_like(cs_all)
    elif cond_mode == "shuf":
        cs_all = cs_all[perm]
    out = []
    with torch.no_grad():
        for bi in range(0, len(items), args.bs):
            B = len(items[bi:bi + args.bs])
            ctxs = torch.tensor(np.stack([a for a, _ in items[bi:bi + args.bs]]), dtype=torch.float32).cuda()
            conds = torch.tensor(np.ascontiguousarray(cs_all[bi:bi + B]), dtype=torch.float32).cuda()
            gid = torch.repeat_interleave(torch.arange(B, device="cuda"), N_S)
            h = pipe.model.encode(context=ctxs.reshape(B * N_S, W), group_ids=gid)[0].last_hidden_state
            xh, target = head(h, cond_of(conds), ctxs)
            out.append(((target - xh) ** 2).cpu().numpy())
    return np.concatenate(out)


def max_score(sq): return sq.mean(axis=2).max(axis=1)


val_items = [(torch.tensor(x).numpy(), np.asarray(c)) for x, c in val_w]
test_items, all_y, all_yl = [], [], []
for u in TEST:
    td = test_data[u]; wt = td["wt"]
    for t in wt:
        test_items.append((((td["X"][t - W + 1:t + 1] - mx) / sx).T, (td["Wm"][t - W + 1:t + 1] - mw) / sw))
    all_y.extend(td["y"]); all_yl.extend(td["yl"])
all_y = np.asarray(all_y, bool); all_yl = np.asarray(all_yl, bool)

rng = np.random.default_rng(0)
res = {"ck": os.path.basename(args.ck), "mode": MODE, "n_val": len(val_items), "n_test": len(test_items), "conds": {}}
t0 = time.time()
for mode in ("true", "zero", "shuf"):
    perm = rng.permutation(len(test_items)) if mode == "shuf" else None
    pv = np.random.default_rng(0).permutation(len(val_items)) if mode == "shuf" else None
    val_max = max_score(np.nan_to_num(sq_batch(val_items, mode, pv), nan=0.0, posinf=1e10, neginf=0.0))
    thr = float(np.percentile(val_max, 99.0))
    ts_max = max_score(np.nan_to_num(sq_batch(test_items, mode, perm), nan=0.0, posinf=1e10, neginf=0.0))
    pred = ts_max > thr
    TP = int((pred & all_y).sum()); FP = int((pred & ~all_y).sum())
    FN = int((~pred & all_y).sum()); TN = int((~pred & ~all_y).sum())
    f1 = 2 * TP / (2 * TP + FP + FN) if (2 * TP + FP + FN) else 0.0
    fpr = FP / (FP + TN) if FP + TN else 0.0
    auc_f = float(roc_auc_score(all_y, ts_max)); auc_l = float(roc_auc_score(all_yl, ts_max))
    res["conds"][mode] = {"auc_full": auc_f, "auc_late": auc_l, "f1": f1, "fpr": fpr, "theta": thr,
                          "score_mean_test": float(ts_max.mean())}
    log(f"  cond={mode:<5} AUC {auc_f:.4f} AUC_late {auc_l:.4f} F1 {f1:.4f} FPR {fpr:.4f} ({time.time()-t0:.0f}s)")

a_t = res["conds"]["true"]["auc_full"]
res["dAUC_zero"] = a_t - res["conds"]["zero"]["auc_full"]
res["dAUC_shuf"] = a_t - res["conds"]["shuf"]["auc_full"]
res["verdict"] = ("COND_CAUSAL: 条件遮蔽造成实质落差(ΔAUC_zero>=0.02)" if res["dAUC_zero"] >= 0.02 else
                  ("COND_IGNORABLE: 条件通路对检测可忽略(ΔAUC_zero<0.005)" if res["dAUC_zero"] < 0.005 else
                   "COND_WEAK: 弱落差(0.005<=ΔAUC_zero<0.02)"))
log(f"  ΔAUC_zero {res['dAUC_zero']:+.4f}  ΔAUC_shuf {res['dAUC_shuf']:+.4f}  → {res['verdict']}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
log(f"[done] {OUT}")
