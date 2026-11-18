# -*- coding: utf-8 -*-
"""fdi_diag.py — FDI-Bench DS02 退化可检测性零训练诊断（2026-11-17）
目的：回答"fdi_armed.py 两臂 AUC<0.5 是模型缺陷还是数据不可识别"。
做法：
  1) 复刻 fdi_armed 的窗口与工况离散（W=30/STR=30, ALT/DTISA/XM 三分位 → 27 格）
  2) 用"前 70% 周期（正常段）"的窗，在每格内逐通道估计均值/标准差
  3) 对正常窗与退化窗分别算 mean|z|（条件归一化后的残差幅度）
     ——正常窗应 ≈ 常数基线；退化窗若显著抬升则退化可检测
  4) 对照：用健康参数 DETA*/CW* 重复同一测量（理论上应显著抬升），作为阳性对照
输出：/root/autodl-tmp/logs_results/fdi_diag.json
"""
import json
import numpy as np
import pyarrow.parquet as pq

P = "/root/autodl-tmp/data/FDI-Bench/DS02/parquet/train.parquet"
OUT = "/root/autodl-tmp/logs_results/fdi_diag.json"
W = 30
STR = 30
NORM_FRAC = 0.70

t = pq.read_table(P).to_pandas()
obs = [c for c in t.columns if c.endswith("_obs")]
hp = [c for c in t.columns if c.startswith("DETA") or c.startswith("CW")]
print(f"rows={len(t)} engines={t.engine_id.nunique()} obs={len(obs)} hp={len(hp)}")


def cell_of(df, edges):
    return tuple(int(np.digitize(df[c], edges[c])) for c in ("ALT", "DTISA", "XM"))


edges = {c: np.quantile(t[c].values, [1 / 3, 2 / 3]) for c in ("ALT", "DTISA", "XM")}

# ---- 收集窗 ----
rows = []  # (cell, is_late, X_obs(W,nc), X_hp(W,nh))
for eng, g in t.groupby("engine_id"):
    g = g.sort_values("flight_cycle")
    n = len(g)
    ncut = int(n * NORM_FRAC)
    Vo = np.nan_to_num(g[obs].values.astype(np.float32))
    Vh = np.nan_to_num(g[hp].values.astype(np.float32))
    cells = np.stack([np.digitize(g[c].values, edges[c]) for c in ("ALT", "DTISA", "XM")], 1)
    for s in range(0, n - W + 1, STR):
        e = s + W
        cell = tuple(np.median(cells[s:e], axis=0).astype(int).tolist())
        rows.append((cell, int(e > ncut), Vo[s:e], Vh[s:e]))

print(f"windows={len(rows)}  late(退化)={sum(r[1] for r in rows)}  cells={len(set(r[0] for r in rows))}")

# ---- 逐格逐通道统计（仅正常窗）----
stats_o, stats_h = {}, {}
for cell, late, Vo, Vh in rows:
    if late:
        continue
    a = stats_o.setdefault(cell, [[], 0])
    a[0].append(Vo)
    a[1] += 1
for cell, (lst, k) in stats_o.items():
    X = np.concatenate(lst, 0)
    stats_o[cell] = (X.mean(0), X.std(0) + 1e-6, k)
    Y = np.concatenate([r[3] for r in rows if r[0] == cell and not r[1]], 0)
    stats_h[cell] = (Y.mean(0), Y.std(0) + 1e-6, k)

gm_o = np.concatenate([r[2] for r in rows if not r[1]], 0)
gmu_o, gsd_o = gm_o.mean(0), gm_o.std(0) + 1e-6
gm_h = np.concatenate([r[3] for r in rows if not r[1]], 0)
gmu_h, gsd_h = gm_h.mean(0), gm_h.std(0) + 1e-6


def zabs(V, cell, which):
    if which == "obs":
        if cell in stats_o:
            mu, sd, _ = stats_o[cell]
        else:
            mu, sd = gmu_o, gsd_o
    else:
        if cell in stats_h:
            mu, sd, _ = stats_h[cell]
        else:
            mu, sd = gmu_h, gsd_h
    return float(np.abs((V - mu) / sd).mean())


res = {}
for which in ("obs", "hp"):
    early, late_ = [], []
    for cell, late, Vo, Vh in rows:
        V = Vo if which == "obs" else Vh
        (late_ if late else early).append(zabs(V, cell, which))
    e, l = np.array(early), np.array(late_)
    res[which] = {
        "zabs_early_mean": round(float(e.mean()), 4),
        "zabs_late_mean": round(float(l.mean()), 4),
        "ratio_late_over_early": round(float(l.mean() / e.mean()), 4),
        "d_late_minus_early_sd": round(float((l.mean() - e.mean()) / (e.std() + 1e-9)), 4),
        "n_early": int(len(e)), "n_late": int(len(l)),
    }
    print(which, res[which])

# ---- 单通道级：条件归一化后晚期相对幅度（通道可识别性排序）----
per_chan = {}
for j, c in enumerate(obs):
    e = np.array([zabs(Vo[:, j:j + 1], cell, "obs") for cell, late, Vo, _ in rows if not late])
    l = np.array([zabs(Vo[:, j:j + 1], cell, "obs") for cell, late, Vo, _ in rows if late])
    per_chan[c] = round(float(l.mean() - e.mean()), 4)
res["per_channel_delta_obs"] = per_chan

# ---- 补充：单工况 0 阶（全局归一化，不看工况）的对比 ----
def zabs_global(V, which):
    mu, sd = (gmu_o, gsd_o) if which == "obs" else (gmu_h, gsd_h)
    return float(np.abs((V - mu) / sd).mean())


for which in ("obs", "hp"):
    e = np.array([zabs_global(Vo if which == "obs" else Vh, which) for cell, late, Vo, Vh in rows if not late])
    l = np.array([zabs_global(Vo if which == "obs" else Vh, which) for cell, late, Vo, Vh in rows if late])
    res[f"global_{which}"] = {
        "zabs_early_mean": round(float(e.mean()), 4),
        "zabs_late_mean": round(float(l.mean()), 4),
        "ratio": round(float(l.mean() / e.mean()), 4),
    }
    print("global", which, res[f"global_{which}"])

with open(OUT, "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("saved", OUT)
