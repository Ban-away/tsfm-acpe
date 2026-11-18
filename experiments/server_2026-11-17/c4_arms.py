#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
c4_arms.py — 航发气路基准（AeroEngine GasPath Diagnosis）两臂对照：a0 / a1

用途：在**含真实瞬态**的数据上检验"条件建模是否有益"，回应审稿 Q2
（当前 DS02/FD00x 均为准静态 R²≈0.999，撑不起"条件驱动动态响应"的主张）。

数据（EngineA，单引擎以避免制造差异混淆）：
  training/noise2  20 文件 = 4 故障部位×(4 温度) + NonFault×4 温度
  testing /noise2  10 文件 = 5 状态 × 2 个**隐藏温度**（Rand1/Rand2）
  noise2 = 固有偏差 + 周期扰动 + 白噪声（最接近实际）

列定义（README 29 列，1-indexed）：
  1 RunTime
  2-5   LowSpool1/2, HighSpool1/2        -> X（转速响应）
  6-8   Inlet T / P / Ps                -> **cond**（环境）
  9-25  风扇 / 压气机 / LPT / 外涵 温压   -> X（其中 17 = 主燃燃油流量）
  26-29 A8 / A9 / 风扇导叶角 / 压气机导叶角 -> **cond**（几何控制指令）

关键设计（针对"测试温度不可见"这一约束）：
  - cond **不使用文件名里的温度**，只用数据内可得的列 6/7/8（进气总温/总压/静压）+ 列 26-29。
    测试时温度虽隐藏，但 T1 是实测值，因此 cond 在训练/测试上口径完全一致 —— 无泄漏。
  - 划分按**温度**做：NonFault −15/0/15 用于训练，NonFault 30 用于验证（θ）。
    验证集是训练中未见的温度，与测试集"隐藏温度"的设定同构。
  - 归一化统计只来自训练窗。

两臂（唯一差异是条件化方式）：
  a0  全局归一化，无 FiLM                      （= A 臂）
  a1  全局归一化 + 窗级 FiLM（cond 7 维窗均值）  （= D 臂）

评估（全部窗级，标签来自文件名）：
  - θ = val NonFault 窗 P99（先验固定，不选优）
  - AUC：8 个故障文件全部窗 vs 2 个 NonFault 文件窗
  - TPR@θ 按故障部位（Fan/HPC/HPT/LPT）、按隐藏温度（Rand1/Rand2）分层
  - FPR@θ 按 NonFault 文件

用法：
  python c4_arms.py --arm a1 --ep 40 [--smoke]
"""
import os, sys, io, json, time, argparse, glob
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, "/root/autodl-tmp/code/src")
import torch
import torch.nn as nn


def log(m): print(m, flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--arm", type=str, default="a1", choices=["a0", "a1", "a2"],
                help="a0=无FiLM a1=FiLM(真实cond) a2=FiLM(训练时打乱cond，阳性/阴性对照)")
ap.add_argument("--engine", type=str, default="EngineA")
ap.add_argument("--noise", type=int, default=2, help="噪声档 0/1/2/3，2=最接近实际")
ap.add_argument("--ep", type=int, default=40)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--acc", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--per-epoch", type=int, default=2048)
ap.add_argument("--drop", type=float, default=0.2)
ap.add_argument("--latent", type=int, default=64)
ap.add_argument("--str", type=int, default=60, help="窗步长")
ap.add_argument("--win", type=int, default=600, help="窗长（采样点，50Hz）")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", type=str, default="")
args = ap.parse_args()

ROOT = ("/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/"
        "Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/"
        "Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines")
MODEL = "/root/autodl-tmp/models/amazon/chronos-2"
OUT = args.out or f"/root/autodl-tmp/logs_results/c4_{args.arm}_seed{args.seed}.json"
if args.smoke:
    args.ep = 1; args.per_epoch = 96; OUT = OUT.replace(".json", "_smoke.json")
    log("[SMOKE] 仅验证管线，不产出结论")

torch.manual_seed(args.seed); np.random.seed(args.seed)

W = args.win
N_COLS = 29
# 列索引（0-based）
X_COLS = [1, 2, 3, 4] + list(range(8, 25))        # 列2-5 + 列9-25 -> 21 通道
C_COLS = [5, 6, 7, 25, 26, 27, 28]                # 列6-8 + 列26-29 -> 7 维条件
X_NAME = (["LowSpool1", "LowSpool2", "HighSpool1", "HighSpool2"] +
          ["FanOutT1", "FanOutT2", "FanOutP1", "FanOutP2",
           "HPCoutT1", "HPCoutT2", "HPCoutPs1", "HPCoutPs2",
           "FuelFlow",
           "LPToutT1", "LPToutT2", "LPToutP1", "LPToutP2",
           "FanExtA", "FanExtB", "FanExtC", "FanExtD"])
C_NAME = ["T1_inlet", "P1_inlet", "Ps1_inlet", "A8", "A9", "FanVane", "CompVane"]
assert len(X_COLS) == 21 and len(X_NAME) == 21, (len(X_COLS), len(X_NAME))
N_CH, N_C = len(X_COLS), len(C_COLS)
log(f"=== C4 航发气路：engine={args.engine} noise={args.noise} arm={args.arm} "
    f"X={N_CH} 通道 cond={N_C} 维 W={W} STR={args.str} ===")


# ===== 数据加载 =====
def parse_fname(fname):
    """TrainNonFault-15 -> (train, NonFault, -15)
       TrainFanFault0 -> (train, Fan, 0)
       TestFanFaultRandTemp1 -> (test, Fan, Rand1)
       TestNonFaultRandTemp1 -> (test, NonFault, Rand1)"""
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
    """只保留 29 字段行（末行是单列垃圾行 `0`）。"""
    with open(fp, "r", encoding="utf-8", errors="replace") as f:
        keep = [l for l in f if l.count(",") == N_COLS - 1]
    arr = np.loadtxt(io.StringIO("".join(keep)), delimiter=",", dtype=np.float32)
    return arr


t_load = time.time()
# 真实结构：{engine}/FlightTrajectoryFor{Training|Testing}/Noise{n}/*.txt
phase_dirs = {}
for d in glob.glob(f"{ROOT}/{args.engine}/*"):
    if not os.path.isdir(d):
        continue
    nm = os.path.basename(d).lower()
    if nm.endswith("training"):
        phase_dirs["training"] = d
    elif nm.endswith("testing"):
        phase_dirs["testing"] = d
log(f"相位目录: { {k: os.path.basename(v) for k, v in phase_dirs.items()} }")
assert "training" in phase_dirs and "testing" in phase_dirs, f"未找到训练/测试相位目录: {phase_dirs}"

tr_files, va_files, te_files = [], [], []
for role_dir, bucket in [("training", "train"), ("testing", "test")]:
    files = sorted(glob.glob(f"{phase_dirs[role_dir]}/Noise{args.noise}/*.txt"))
    log(f"  {role_dir}/Noise{args.noise}: {len(files)} 文件")
    for fp in files:
        role, fault, temp = parse_fname(fp)
        if bucket == "train":
            if fault != "NonFault":
                continue                              # 训练只用正常数据
            (va_files if temp == "30" else tr_files).append((fp, fault, temp))
        else:
            te_files.append((fp, fault, temp))
log(f"文件：训练 {len(tr_files)} / 验证 {len(va_files)} / 测试 {len(te_files)}")
assert len(tr_files) >= 3 and len(va_files) >= 1 and len(te_files) == 10, \
    (len(tr_files), len(va_files), len(te_files))


def build_windows(files, tag):
    """逐文件切窗，返回 (索引列表, 文件表)"""
    store, meta = [], []
    for fi, (fp, fault, temp) in enumerate(files):
        arr = load29(fp)
        X = arr[:, X_COLS]; C = arr[:, C_COLS]
        sid = len(store); store.append((X, C))
        n_end = (len(arr) - W) // args.str + 1
        for k in range(n_end):
            meta.append((sid, k * args.str + W - 1, fi))
    log(f"  {tag}: {len(files)} 文件 -> {len(meta):,} 窗")
    return store, meta, [{"file": os.path.basename(f[0]), "fault": f[1], "temp": f[2]} for f in files]


tr_store, tr_meta, tr_tab = build_windows(tr_files, "train")
va_store, va_meta, va_tab = build_windows(va_files, "val")
te_store, te_meta, te_tab = build_windows(te_files, "test")
log(f"加载耗时 {time.time()-t_load:.0f}s")


def get_win(store, sid, end):
    X, C = store[sid]
    return X[end - W + 1:end + 1], C[end - W + 1:end + 1]


# ===== 归一化（只用训练窗）=====
samp = np.random.choice(len(tr_meta), min(2000, len(tr_meta)), replace=False)
xs, cs = [], []
for i in samp:
    xw, cw = get_win(tr_store, *tr_meta[i][:2])
    xs.append(xw); cs.append(cw)
Xs = np.concatenate(xs); Cs = np.concatenate(cs)
mx, sx = Xs.mean(0), Xs.std(0) + 1e-6
mc, sc = Cs.mean(0), Cs.std(0) + 1e-6
log(f"归一化统计来自 {len(samp)} 训练窗；X 尺度范围 {sx.min():.3f}~{sx.max():.1f}")


# ===== 模型 =====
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
    """窗级池化 -> 隐向量 -> （可选 FiLM）-> 解码整窗"""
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
pipe.model.train()

with torch.no_grad():
    probe = torch.zeros(1 * N_CH, W, device="cuda")
    h0 = pipe.model.encode(context=probe, group_ids=torch.zeros(1 * N_CH, dtype=torch.long, device="cuda"))[0].last_hidden_state
T_TOK = int(h0.shape[1]) - 2
D_M = int(h0.shape[-1])
log(f"  encode 输出 token 数 T={T_TOK}，d_model={D_M}")

USE_FILM = args.arm in ("a1", "a2")
SHUF_COND = args.arm == "a2"          # 训练时打乱 cond，评估用真实 cond（口径同 DS02 的 D_shuf）
head = Head(N_CH, D_M, W, args.latent, N_C, args.drop, USE_FILM).cuda()
params = list(head.parameters()) + [p for p in pipe.model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr)
log(f"=== arm={args.arm} use_film={USE_FILM} ep={args.ep} bs={args.bs} acc={args.acc} ===")


def batch_tensors(meta_sub, store):
    xs, cds = [], []
    for sid, end, _ in meta_sub:
        xw, cw = get_win(store, sid, end)
        xs.append(((xw - mx) / sx).T)                 # (ns, W)
        cds.append((cw.mean(0) - mc) / sc)             # (N_C,)
    return (torch.tensor(np.stack(xs), dtype=torch.float32, device="cuda"),
            torch.tensor(np.stack(cds), dtype=torch.float32, device="cuda"))


def fwd(ctx, cnd):
    B = ctx.shape[0]
    h = pipe.model.encode(context=ctx.reshape(B * N_CH, W),
                          group_ids=torch.repeat_interleave(torch.arange(B, device="cuda"), N_CH))[0].last_hidden_state
    return head(h, cnd, ctx)


# ===== 训练 =====
t0 = time.time()
for ep in range(args.ep):
    idx = np.random.choice(len(tr_meta), min(args.per_epoch, len(tr_meta)), replace=False)
    tot = 0.0; nb = 0
    for bi in range(0, len(idx), args.bs):
        sub = [tr_meta[i] for i in idx[bi:bi + args.bs]]
        ctx, cnd = batch_tensors(sub, tr_store)
        if SHUF_COND and cnd.shape[0] > 1:
            cnd = cnd[torch.randperm(cnd.shape[0], device=cnd.device)]
        xh, tg = fwd(ctx, cnd)
        loss = ((tg - xh) ** 2).mean() / args.acc
        loss.backward()
        if (bi // args.bs + 1) % args.acc == 0:
            opt.step(); opt.zero_grad(set_to_none=True)
        tot += float(loss.detach()) * args.acc; nb += 1
    log(f"  Ep {ep+1}: loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)")


# ===== 评估 =====
@torch.no_grad()
def score_windows(meta_list, store, ebs=16):
    out = []
    for bi in range(0, len(meta_list), ebs):
        sub = meta_list[bi:bi + ebs]
        ctx, cnd = batch_tensors(sub, store)
        xh, tg = fwd(ctx, cnd)
        out.append(((tg - xh) ** 2).mean(dim=2).max(dim=1).values.cpu().numpy())
    return np.concatenate(out)


pipe.model.eval(); head.eval()
if args.smoke:                     # 冒烟只抽前 600 窗评估，避免等 1.8 万窗前向
    va_meta = va_meta[:600]; te_meta = te_meta[:600]
    log(f"[SMOKE] 评估抽样 va={len(va_meta)} te={len(te_meta)}")
s_va = score_windows(va_meta, va_store)
theta = float(np.percentile(s_va, 99))
log(f"  θ(val NonFault@30℃ P99) = {theta:.6f}  (n_val={len(s_va)})")

s_te = score_windows(te_meta, te_store)
fi = np.array([m[2] for m in te_meta])
fault_of = np.array([te_tab[f]["fault"] for f in fi])
temp_of = np.array([te_tab[f]["temp"] for f in fi])
is_fault = fault_of != "NonFault"

# AUC：故障窗 vs 正常窗
def auc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


res = {"arm": args.arm, "seed": args.seed, "engine": args.engine, "noise": args.noise,
       "W": W, "STR": args.str, "n_ch": N_CH, "cond_dim": N_C, "theta": theta,
       "use_film": USE_FILM, "shuf_cond": SHUF_COND,
       "n_train_win": len(tr_meta), "n_val_win": len(va_meta), "n_test_win": len(te_meta),
       "train_time_s": time.time() - t0,
       "auc": auc(is_fault.astype(int), s_te),
       "fpr_normal": float((s_te[~is_fault] > theta).mean()),
       "tpr_overall": float((s_te[is_fault] > theta).mean()),
       "score_mean_normal": float(s_te[~is_fault].mean()),
       "score_mean_fault": float(s_te[is_fault].mean())}

# 分层：故障部位 × 隐藏温度
by_fault = {}
for f in ["Fan", "HPC", "HPT", "LPT"]:
    m = fault_of == f
    if m.sum(): by_fault[f] = float((s_te[m] > theta).mean())
res["tpr_by_fault"] = by_fault
by_temp = {}
for t in sorted(set(temp_of)):
    m = temp_of == t
    by_temp[t] = {"n_win": int(m.sum()),
                  "tpr_fault": float((s_te[m & is_fault] > theta).mean()) if (m & is_fault).sum() else float("nan"),
                  "fpr_normal": float((s_te[m & ~is_fault] > theta).mean()) if (m & ~is_fault).sum() else float("nan")}
res["by_hidden_temp"] = by_temp
# 综合分：沿用主表五指标（无 PR-AUC 时用 TPR 替代 recall）
res["composite5"] = float(np.nanmean([
    res["auc"], res["tpr_overall"], 1 - res["fpr_normal"],
    res["score_mean_fault"] / (res["score_mean_fault"] + res["score_mean_normal"] + 1e-12) * 2,
    np.nanmean(list(by_fault.values())) if by_fault else np.nan]))

log(f"  AUC={res['auc']:.4f}  TPR={res['tpr_overall']:.4f}  FPR={res['fpr_normal']:.4f}")
log("  分部位 TPR: " + "  ".join(f"{k}={v:.3f}" for k, v in by_fault.items()))
for t, v in by_temp.items():
    log(f"  温度 {t}: n={v['n_win']:5d}  TPR={v['tpr_fault']:.3f}  FPR={v['fpr_normal']:.3f}")
log(f"  score mean 正常={res['score_mean_normal']:.5f} 故障={res['score_mean_fault']:.5f}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
torch.save({"head": head.state_dict(), "enc": pipe.model.state_dict(),
            "norm": {"mx": mx, "sx": sx, "mc": mc, "sc": sc},
            "meta": {"W": W, "STR": args.str, "n_sensors": N_CH, "arm": args.arm,
                     "use_film": USE_FILM, "T": T_TOK, "x_cols": X_COLS, "c_cols": C_COLS,
                     "x_name": X_NAME, "c_name": C_NAME}},
           OUT.replace(".json", "_ck.pt"))
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
log(f"[done] -> {OUT}")
