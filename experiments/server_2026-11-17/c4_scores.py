#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C16 逐窗分数落盘（零训练，纯前向）：载入 c4_arms.py 训练所得 ck.pt，
对 val/test 全窗重打分并保存逐窗分数与元数据 npz，供残差方差分解。
用法: python c4_scores.py --arm a1 --ck /root/autodl-tmp/logs_results/c4_a1_s42_ep80_ck.pt
      --out /root/autodl-tmp/logs_results/c4_a1_s42_ep80_scores.npz
仅做 GPU 前向，约 2-4 分钟/臂。"""
import os, sys, io, json, time, argparse, glob
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
import torch.nn as nn


def log(m): print(m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--arm", type=str, default="a1", choices=["a0", "a1"])
ap.add_argument("--engine", type=str, default="EngineA")
ap.add_argument("--noise", type=int, default=2)
ap.add_argument("--ck", type=str, required=True)
ap.add_argument("--out", type=str, default="")
ap.add_argument("--str", type=int, default=60)
ap.add_argument("--win", type=int, default=600)
args = ap.parse_args()

ROOT = ("/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/"
        "Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/"
        "Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines")
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = args.out or f"/root/autodl-tmp/logs_results/c4_{args.arm}_ep80_scores.npz"

W = args.win
N_COLS = 29
X_COLS = [1, 2, 3, 4] + list(range(8, 25))
C_COLS = [5, 6, 7, 25, 26, 27, 28]
X_NAME = (["LowSpool1", "LowSpool2", "HighSpool1", "HighSpool2"] +
          ["FanOutT1", "FanOutT2", "FanOutP1", "FanOutP2",
           "HPCoutT1", "HPCoutT2", "HPCoutPs1", "HPCoutPs2",
           "FuelFlow",
           "LPToutT1", "LPToutT2", "LPToutP1", "LPToutP2",
           "FanExtA", "FanExtB", "FanExtC", "FanExtD"])
C_NAME = ["T1_inlet", "P1_inlet", "Ps1_inlet", "A8", "A9", "FanVane", "CompVane"]
N_CH, N_C = len(X_COLS), len(C_COLS)


def parse_fname(fname):
    stem = os.path.splitext(os.path.basename(fname))[0]
    role = "train" if stem.startswith("Train") else ("test" if stem.startswith("Test") else "other")
    rest = stem[5:] if role == "train" else stem[4:]
    if "NonFault" in rest:
        attr = rest.replace("NonFault", "")
        if attr.startswith("RandTemp"):
            return role, "NonFault", "Rand" + attr[len("RandTemp"):]
        return role, "NonFault", attr
    fault = rest.split("Fault")[0]
    if "RandTemp" in rest:
        return role, fault, "Rand" + rest.split("RandTemp")[-1]
    return role, fault, rest.split("Fault")[-1]


def load29(fp):
    with open(fp, "r", encoding="utf-8", errors="replace") as f:
        keep = [l for l in f if l.count(",") == N_COLS - 1]
    return np.loadtxt(io.StringIO("".join(keep)), delimiter=",", dtype=np.float32)


USE_FILM = args.arm == "a1"
ck = torch.load(args.ck, map_location="cpu", weights_only=False)
meta_ck = ck["meta"]
norm = ck["norm"]
mx, sx, mc, sc = norm["mx"], norm["sx"], norm["mc"], norm["sc"]
assert meta_ck["W"] == W and meta_ck["STR"] == args.str and meta_ck["n_sensors"] == N_CH
assert meta_ck["use_film"] == USE_FILM, (meta_ck["use_film"], USE_FILM)
log(f"ck 载入 OK: arm={meta_ck['arm']} use_film={meta_ck['use_film']} W={W}")

t_load = time.time()
phase_dirs = {}
for d in glob.glob(f"{ROOT}/{args.engine}/*"):
    nm = os.path.basename(d).lower()
    if nm.endswith("training"):
        phase_dirs["training"] = d
    elif nm.endswith("testing"):
        phase_dirs["testing"] = d
assert "training" in phase_dirs and "testing" in phase_dirs

va_files, te_files = [], []
files = sorted(glob.glob(f"{phase_dirs['testing']}/Noise{args.noise}/*.txt"))
for fp in files:
    role, fault, temp = parse_fname(fp)
    te_files.append((fp, fault, temp))
files = sorted(glob.glob(f"{phase_dirs['training']}/Noise{args.noise}/*.txt"))
for fp in files:
    role, fault, temp = parse_fname(fp)
    if fault == "NonFault" and temp == "30":
        va_files.append((fp, fault, temp))
assert len(te_files) == 10 and len(va_files) == 1, (len(te_files), len(va_files))


def build_windows(files, tag):
    store, meta = [], []
    for fi, (fp, fault, temp) in enumerate(files):
        arr = load29(fp)
        store.append((arr[:, X_COLS], arr[:, C_COLS]))
        n_end = (len(arr) - W) // args.str + 1
        for k in range(n_end):
            meta.append((len(store) - 1, k * args.str + W - 1, fi))
    log(f"  {tag}: {len(files)} 文件 -> {len(meta):,} 窗")
    return store, meta, [{"file": os.path.basename(f[0]), "fault": f[1], "temp": f[2]} for f in files]


va_store, va_meta, va_tab = build_windows(va_files, "val")
te_store, te_meta, te_tab = build_windows(te_files, "test")
log(f"加载耗时 {time.time()-t_load:.0f}s")


def get_win(store, sid, end):
    X, C = store[sid]
    return X[end - W + 1:end + 1], C[end - W + 1:end + 1]


from chronos import Chronos2Pipeline
from chronos.chronos_bolt import InstanceNorm


class IdentityNorm(nn.Module):
    def forward(self, x, loc_scale=None):
        s = x.shape
        return x, (torch.zeros(*s[:-1], 1, device=x.device, dtype=x.dtype),
                   torch.ones(*s[:-1], 1, device=x.device, dtype=x.dtype))

    def inverse(self, x, loc_scale):
        return x


class Head(nn.Module):
    def __init__(self, ns, dm, win, lat, cond_dim, drop, use_film):
        super().__init__()
        enc = ns * dm
        self.to_mu = nn.Linear(enc, lat); self.to_logvar = nn.Linear(enc, lat)
        self.film = nn.Linear(cond_dim, lat * 2) if use_film else None
        self.from_latent = nn.Linear(lat, enc)
        self.recon = nn.Linear(dm, win)
        self.ns, self.dm, self.win, self.lat = ns, dm, win, lat
        self.drop = nn.Dropout(drop)

    def forward(self, h, cond, ctxs):
        B = h.shape[0] // self.ns
        pooled = h[:, :-2, :].mean(dim=1).reshape(B, self.ns, self.dm)
        mu = self.to_mu(self.drop(pooled.reshape(B, -1)))
        z = mu
        if self.film is not None:
            g, b = self.film(cond).chunk(2, dim=-1)
            z = z * (1 + g) + b
        hd = self.from_latent(z).reshape(B, self.ns, self.dm)
        return self.recon(hd), ctxs


log("加载 Chronos-2 ...")
pipe = Chronos2Pipeline.from_pretrained(MODEL, device_map="cuda")
for nm, mod in list(pipe.model.named_modules()):
    if isinstance(mod, InstanceNorm):
        parts = nm.split('.'); parent = pipe.model
        for p in parts[:-1]: parent = getattr(parent, p)
        setattr(parent, parts[-1], IdentityNorm())
pipe.model.load_state_dict(ck["enc"])
pipe.model.eval()

with torch.no_grad():
    probe = torch.zeros(1 * N_CH, W, device="cuda")
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(1 * N_CH, dtype=torch.long, device="cuda"))[0].last_hidden_state
T_TOK = int(h0.shape[1]) - 2
D_M = int(h0.shape[-1])
head = Head(N_CH, D_M, W, 64, N_C, 0.2, USE_FILM).cuda()
head.load_state_dict(ck["head"])
head.eval()
log(f"T={T_TOK} D_M={D_M}")


def batch_tensors(meta_sub, store):
    xs, cds, cs_raw = [], [], []
    for sid, end, _ in meta_sub:
        xw, cw = get_win(store, sid, end)
        xs.append(((xw - mx) / sx).T)
        cds.append((cw.mean(0) - mc) / sc)
        cs_raw.append(cw.mean(0))
    return (torch.tensor(np.stack(xs), dtype=torch.float32, device="cuda"),
            torch.tensor(np.stack(cds), dtype=torch.float32, device="cuda"),
            np.stack(cs_raw))


def fwd(ctx, cnd):
    B = ctx.shape[0]
    h = pipe.model.encode(context=ctx.reshape(B * N_CH, W),
                          group_ids=torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH))[0].last_hidden_state
    return head(h, cnd, ctx)


@torch.no_grad()
def score_windows(meta_list, store, ebs=16):
    out, conds = [], []
    for bi in range(0, len(meta_list), ebs):
        sub = meta_list[bi:bi + ebs]
        ctx, cnd, craw = batch_tensors(sub, store)
        xh, tg = fwd(ctx, cnd)
        out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
        conds.append(craw)
        if (bi // ebs) % 100 == 0:
            log(f"  [{tag_now}] {bi}/{len(meta_list)} ({time.time()-t0:.0f}s)")
    return np.concatenate(out), np.concatenate(conds)


t0 = time.time()
tag_now = "val"
s_va, _ = score_windows(va_meta, va_store)
theta = float(np.percentile(s_va, 99))
log(f"theta(val P99)={theta:.6f}")
tag_now = "test"
s_te, c_te_raw = score_windows(te_meta, te_store)

fi = np.array([m[2] for m in te_meta])
fault_of = np.array([te_tab[f]["fault"] for f in fi])
temp_of = np.array([te_tab[f]["temp"] for f in fi])
win_end = np.array([m[1] for m in te_meta])
is_fault = fault_of != "NonFault"


def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


res = {"arm": args.arm, "theta_recomputed": theta, "n_val": int(len(s_va)),
       "n_test": int(len(s_te)), "auc": auc(is_fault.astype(int), s_te),
       "fpr": float((s_te[~is_fault] > theta).mean()),
       "tpr": float((s_te[is_fault] > theta).mean())}
log(f"复算 AUC={res['auc']:.4f} FPR={res['fpr']:.4f} TPR={res['tpr']:.4f}")
with open(OUT.replace(".npz", "_check.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)

np.savez_compressed(OUT, s_te=s_te, s_va=s_va, fault_of=fault_of, temp_of=temp_of,
                    fi=fi, win_end=win_end, cond_raw=c_te_raw,
                    c_name=np.array(C_NAME), theta=theta)
log(f"[done] -> {OUT}  总耗时 {time.time()-t0:.0f}s")
