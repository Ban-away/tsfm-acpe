# -*- coding: utf-8 -*-
"""C9 可辨识性分析 —— 传感器偏移中"可被工况变化解释"的份额（零训练，纯数据）。

理论：
  设传感器响应 x (n_ch) 由运行条件 u (n_u) 驱动，一阶响应面 J = dx/du (n_ch x n_u)。
  工况变化可达的传感器空间是 J 的列空间 span(J)，维数 <= n_u（本数据集 4）。
  对"通道 c 单独偏移 delta = a * e_c"这一异常方向，其可被工况解释的份额为
      explained_c = e_c^T P e_c = P_cc,    P = U_r U_r^T (J 的左奇异向量张成的投影)
  可辨识度（不可被工况解释的份额）：
      I_c = sqrt(1 - P_cc)  = || (I-P) e_c || / ||e_c||
  含义：I_c 是该通道异常中"任何仅依赖 (u, x) 的模型都无法归因于工况"的比例。
        I_c 低 -> 该通道的偏移与工况响应共线，原理上不可与工况变化区分。
  注意：I_c 是"线性响应面"下的下界。真实模型还能利用时序形状/非线性/多变量耦合，
        故实测检出率可以高于 I_c，两者之差即为"超出线性工况解释的额外信息量"。

判据（预注册）：
  秩 r = rank(J) <= 4，报 r 与奇异值谱
  I_c < 0.5  -> 弱可辨识通道（第 6 章必须声明为该方法的可辨识性边界）
  与 C7 per-channel 检出率对照：若 I_c 低但仍高检出 -> 说明模型用的是动态/非线性信息

用法: python c9_identifiability.py --out <json> [--smoke]
"""
import numpy as np, sys, io, os, json, argparse, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, "/root/autodl-tmp/code/src")

def log(m): print(m, flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=str, default="/root/autodl-tmp/logs_results/c9_identifiability.json")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--max-rows", type=int, default=400000, help="健康行抽样上限（全机组合并）")
ap.add_argument("--n-ref", type=int, default=50, help="计算局部 Jacobian 的参考点个数")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
SMOKE = args.smoke
if SMOKE:
    args.out = args.out.replace(".json", "_smoke.json")
    args.max_rows = 20000
    args.n_ref = 5

TU = [2, 5, 10, 16, 18]
DS02 = "/root/autodl-tmp/data/N-CMAPSS/data_set/N-CMAPSS_DS02-006.h5"
W_var = ["alt", "Mach", "TRA", "T2"]
log(f"=== C9 可辨识性分析 (smoke={SMOKE}, max_rows={args.max_rows}) ===")

from tsfm_acpe.config import load_config
from tsfm_acpe.data import get_adapter

cfg_data = load_config(None, {"data.kind": "ncmapss", "data.path": DS02, "data.dataset": "DS02"})
adapter = get_adapter(cfg_data)
var_names = adapter.var_names()
X_names = list(var_names[0]); W_names = list(var_names[1])
log(f"  传感器 {len(X_names)}: {X_names}")
log(f"  条件 {len(W_names)}: {W_names}")
assert W_names[:4] == W_var, f"条件列名不符: {W_names[:4]}"

# ===== 采集健康行（cyc < 3）=====
Us, Xs, per_unit_rows = [], [], {}
rng = np.random.default_rng(args.seed)
for u in TU:
    ud = adapter.load_unit(u)
    X, Wm, cyc = ud["X"], ud["W"], ud["cyc"]
    m = cyc < 3
    n = int(m.sum())
    per_unit_rows[str(u)] = n
    Us.append(Wm[m]); Xs.append(X[m])
    log(f"  unit {u}: 健康行 {n}")
U = np.concatenate(Us).astype(np.float64)
X = np.concatenate(Xs).astype(np.float64)
n_all = len(U)
if n_all > args.max_rows:
    idx = rng.choice(n_all, args.max_rows, replace=False)
    U, X = U[idx], X[idx]
log(f"  拟合样本 n={len(U)}")

# ===== 标准化 u（数值稳定），x 保留原尺度 =====
mu_u = U.mean(0); sd_u = U.std(0) + 1e-12
Uz = (U - mu_u) / sd_u
n_ch = X.shape[1]; n_u = U.shape[1]

def build_feat(Uz):
    cols = [np.ones((Uz.shape[0], 1)), Uz]
    for i in range(n_u): cols.append((Uz[:, i] ** 2)[:, None])
    for i in range(n_u):
        for j in range(i + 1, n_u):
            cols.append((Uz[:, i] * Uz[:, j])[:, None])
    return np.hstack(cols)

F = build_feat(Uz)
# 最小二乘：beta (p, n_ch)
beta, *_ = np.linalg.lstsq(F, X, rcond=None)
pred = F @ beta
r2 = 1 - ((X - pred) ** 2).sum(0) / ((X - X.mean(0)) ** 2).sum(0)
log(f"  二次响应面拟合 R^2: min={r2.min():.3f} median={np.median(r2):.3f} max={r2.max():.3f}")
log(f"    低拟合通道 (R^2<0.5): {[X_names[i] for i in np.where(r2 < 0.5)[0]]}")

def jac_at(u0z):
    """在标准化点 u0z 处的 dx/du_std，返回 (n_ch, n_u)"""
    J = beta[1:1 + n_u].T.copy()                       # 一次项
    J += beta[1 + n_u:1 + 2 * n_u].T * (2 * u0z)[None, :]   # 二次项
    k = 1 + 2 * n_u
    for i in range(n_u):
        for j in range(i + 1, n_u):
            J[:, i] += beta[k] * u0z[j]
            J[:, j] += beta[k] * u0z[i]
            k += 1
    return J / sd_u[None, :]                            # 换回原始 u 尺度 -> dx/du_raw

def ident_at(u0z):
    J = jac_at(u0z)                                     # (n_ch, n_u)
    Uu, S, Vt = np.linalg.svd(J, full_matrices=False)
    tol = S[0] * 1e-8 if S.size else 0.0
    r = int((S > tol).sum())
    Ur = Uu[:, :r]
    P = Ur @ Ur.T                                        # (n_ch, n_ch)
    I = np.sqrt(np.clip(1.0 - np.diag(P), 0.0, 1.0))     # 可辨识度
    return J, S, r, I, P

# ===== 参考点：训练健康行的分位中位（+ 随机若干点做稳健性）=====
u0 = np.zeros(n_u)                                      # 标准化空间的原点 = 训练中位工况
J0, S0, r0, I0, P0 = ident_at(u0)
log(f"\n  参考点（训练中位工况）: rank(J)={r0}, 奇异值={np.round(S0,4).tolist()}")
log("  通道可辨识度 I_c:")
order = np.argsort(I0)
for i in order:
    log(f"    {X_names[i]:10s} I={I0[i]:.3f}  被工况解释={1-I0[i]:.3f}  R^2_fit={r2[i]:.3f}")

# 随机参考点稳健版
ref_idx = rng.choice(len(U), min(args.n_ref, len(U)), replace=False)
I_rand = np.stack([ident_at(Uz[i])[3] for i in ref_idx])   # (n_ref, n_ch)
I_mean = I_rand.mean(0); I_sd = I_rand.std(0)
log("\n  50 参考点稳健版 I_c (mean +- sd):")
for i in np.argsort(I_mean):
    log(f"    {X_names[i]:10s} {I_mean[i]:.3f} +- {I_sd[i]:.3f}")

# ===== 等效工况位移：单通道 1 sigma（归一化空间）偏移可由多大的 u 变化解释 =====
sx = X.std(0) + 1e-12            # 与训练归一化同源的 sigma（原始尺度）
du_eq = {}
Jpinv = np.linalg.pinv(J0)       # (n_u, n_ch)
for c in range(n_ch):
    dx = np.zeros(n_ch); dx[c] = sx[c]        # 1 sigma 原始尺度偏移
    du = Jpinv @ dx                            # 最小二乘等效工况位移
    du_eq[X_names[c]] = {"du": du.tolist(),
                         "explained_frac": float(1 - I0[c] ** 2),
                         "residual_frac": float(I0[c])}
log("\n  1 sigma 偏移的等效工况位移（alt/Mach/TRA/T2，原始单位）:")
for c in np.argsort(I0)[:5]:
    d = np.round(du_eq[X_names[c]]["du"], 4).tolist()
    log(f"    {X_names[c]:10s} I={I0[c]:.3f}  du={d}")

# ===== 正则化/共线性检查：条件变量之间是否高度共线 =====
C = np.corrcoef(Uz.T)
log("\n  条件变量相关矩阵:")
for i, nm in enumerate(W_names[:n_u]):
    log(f"    {nm:6s} " + " ".join(f"{C[i,j]:+.2f}" for j in range(n_u)))
# 条件变量自身的有效秩（VIF 思路）
sv_u = np.linalg.svd(Uz, compute_uv=False)
log(f"  条件矩阵奇异值={np.round(sv_u,2).tolist()} -> 条件有效秩 "
    f"{(sv_u / sv_u[0] > 0.05).sum()}/{n_u}")

# ===== 判据 =====
buckets = {"strong(I>=0.8)": [], "moderate(0.5-0.8)": [], "weak(I<0.5)": []}
for i, nm in enumerate(X_names):
    I = I_mean[i]
    k = "strong(I>=0.8)" if I >= 0.8 else ("moderate(0.5-0.8)" if I >= 0.5 else "weak(I<0.5)")
    buckets[k].append(nm)
log("\n  可辨识性分层:")
for k, v in buckets.items():
    log(f"    {k}: {v}")
verdict = ("BOUNDARY_FOUND: 存在弱可辨识通道，第 6 章须写成可辨识性边界"
           if buckets["weak(I<0.5)"] else
           "ALL_IDENTIFIABLE: 所有通道偏移均显著超出工况可达子空间")
results = {
    "smoke": SMOKE, "n_rows_fit": int(len(U)), "per_unit_healthy_rows": per_unit_rows,
    "cond_vars": W_names[:n_u], "sensor_names": X_names,
    "r2_fit": dict(zip(X_names, [float(v) for v in r2])),
    "rank_J": r0, "singular_values_J": [float(v) for v in S0],
    "ident_at_median": dict(zip(X_names, [float(v) for v in I0])),
    "ident_mean": dict(zip(X_names, [float(v) for v in I_mean])),
    "ident_sd": dict(zip(X_names, [float(v) for v in I_sd])),
    "explained_frac": dict(zip(X_names, [float(v) for v in (1 - I_mean ** 2)])),
    "du_per_sigma": du_eq,
    "cond_corr": C.tolist(), "cond_singular_values": [float(v) for v in sv_u],
    "buckets": buckets, "verdict": verdict,
    "note": ("I_c = sqrt(1-P_cc) 为线性响应面下的可辨识下界；"
             "实测检出率高于 I_c 的部分来自时序形状/非线性信息"),
}
with open(args.out, "w") as f:
    json.dump(results, f, indent=2, default=str)
log(f"\n判读: {verdict}")
log(f"结果: {args.out}")
log("Done.")
