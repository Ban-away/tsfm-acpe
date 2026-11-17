# -*- coding: utf-8 -*-
"""fd00x_condsep.py — FD00x 工况可分性诊断（零训练，2026-11-17）
问题：FD002 与 FD004 同为 6 档工况，但 FiLM 增益符号相反（ΔAUC −0.019 vs +0.102）。
假设：起作用的不是"档数"而是"档间可分性"——若工况在特征空间高度重叠，FiLM 的条件向量
      无法指示"当前处于哪种物理状态"，调制只是加噪。
度量（全部在窗级特征 = 窗内 21 通道均值上计算，仅用 train 文件，无需标签）：
  1) eta2 = 档间方差 / 总方差（工况解释的方差占比，越高越可分）
  2) silhouette（cond 为簇标签，余弦距离）
  3) 档间质心平均距离（以池化 sd 为单位）
  4) 剩余可分性 = 1 − eta2（工况无法解释的部分，FiLM 无法改善）
"""
import json
import os
import numpy as np

DATA = "/root/autodl-tmp/data/C-MAPSS"
OUT = "/root/autodl-tmp/logs_results/fd00x_condsep.json"
W, STR = 30, 30
ROUND = (0, 2, 0)


def load(ds):
    if ds in ("fd001", "fd003"):
        fn = f"train_FD00{ds[-1]}.txt"
    else:
        fn = f"train_FD00{ds[-1]}.txt"
    p = os.path.join(DATA, fn)
    if not os.path.exists(p):
        for cand in (fn.lower(), fn.replace("FD00", "FD00")):
            q = os.path.join(DATA, cand)
            if os.path.exists(q):
                p = q
                break
    a = np.loadtxt(p)  # 空白分隔，非逗号
    return a


def windows(a):
    keys, feats = [], []
    for u in np.unique(a[:, 0]):
        g = a[a[:, 0] == u]
        n = len(g)
        for s in range(0, n - W + 1, STR):
            w = g[s:s + W]
            st = w[:, 2:5]
            # 逐 timestep 离散后再取众数（先平均再舍入会产生伪档，实测 603 档 vs 正确 6 档）
            per = [tuple(round(float(st[i, j]), ROUND[j]) for j in range(3)) for i in range(len(st))]
            k = max(set(per), key=per.count)
            keys.append(k)
            feats.append(w[:, 5:].mean(0))
    return np.array(feats), keys


def eta2(F, keys):
    F = np.asarray(F, float)
    tot = F.var(0).sum()
    within = 0.0
    uk = sorted(set(keys), key=str)
    for k in uk:
        m = np.array([x == k for x in keys])
        if m.sum() > 1:
            within += F[m].var(0).sum() * m.sum()
    within /= len(F)
    return float(1 - within / (tot + 1e-12)), len(uk)


def silhouette(F, keys):
    uk = sorted(set(keys), key=str)
    if len(uk) < 2:
        return None
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    idx = {k: np.array([i for i, x in enumerate(keys) if x == k]) for k in uk}
    S = Fn @ Fn.T
    sil = []
    for i in range(len(F)):
        k = keys[i]
        own = idx[k][idx[k] != i]
        if len(own) == 0:
            continue
        a = 1 - S[i, own].mean()
        b = min(1 - S[i, idx[o]].mean() for o in uk if o != k and len(idx[o]) > 0)
        sil.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(sil))


def centroid_dist(F, keys):
    uk = sorted(set(keys), key=str)
    if len(uk) < 2:
        return None
    sd = F.std(0) + 1e-12
    C = np.array([F[np.array([x == k for x in keys])].mean(0) for k in uk]) / sd
    d = []
    for i in range(len(uk)):
        for j in range(i + 1, len(uk)):
            d.append(np.linalg.norm(C[i] - C[j]))
    return float(np.mean(d))


res = {}
for ds in ("fd001", "fd003", "fd002", "fd004"):
    a = load(ds)
    if a is None:
        print(ds, "MISSING")
        continue
    F, keys = windows(a)
    F = (F - F.mean(0)) / (F.std(0) + 1e-12)
    e2, nc = eta2(F, keys)
    sil = silhouette(F, keys)
    cd = centroid_dist(F, keys)
    res[ds] = {"n_windows": int(len(F)), "n_cond": nc, "eta2": round(e2, 4),
               "silhouette": None if sil is None else round(sil, 4),
               "centroid_dist_sd": None if cd is None else round(cd, 4),
               "unexplained_frac": round(1 - e2, 4)}
    print(f"{ds}: win={len(F)} n_cond={nc} eta2={e2:.4f} sil={sil} cd={cd}")

print()
print("对照：FiLM ΔAUC(D−A)  fd001 -0.021 | fd003 +0.006 | fd002 -0.019 | fd004 +0.102")
print("若 eta2(fd004) > eta2(fd002) 则'可分性假说'成立")
with open(OUT, "w") as f:
    json.dump(res, f, indent=2)
print("saved", OUT)
