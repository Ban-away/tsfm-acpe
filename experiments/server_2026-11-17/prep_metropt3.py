# -*- coding: utf-8 -*-
"""MetroPT-3 预处理：与 MetroPT-2022 同构，产出 e5_arms.py 可直接读的 npz。

- 输入：/root/autodl-tmp/data/MetroPT-3/MetroPT3(AirCompressor).csv（1,516,948 行，10 s 采样）
- 输出：metropt3_clean.npz  (X, state, channels)
        metropt3_windows.npz(starts, split, purity)
- W=600 点（100 min）、STR=60 点（10 min）；split 按时间 70/15/15
- state = COMP 位；语义按 memory 约定只称 mode-A(COMP=1)/mode-B(COMP=0)，不解释成"运行/停机"
"""
import json
import os

import numpy as np
import pandas as pd

CSV = "/root/autodl-tmp/data/MetroPT-3/MetroPT3(AirCompressor).csv"
OUT = "/root/autodl-tmp/data/MetroPT-3"
W, STR = 600, 60

# 与 E5 注入通道一一对应（MetroPT-2022 的 Flowmeter → MetroPT-3 的 Caudal_impulses）
CH = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs",
      "Oil_temperature", "Motor_current", "Caudal_impulses"]

df = pd.read_csv(CSV)
df.columns = [c.strip() for c in df.columns]
print("raw", df.shape, flush=True)
missing = [c for c in CH + ["COMP"] if c not in df.columns]
assert not missing, f"缺列 {missing}"

df = df.dropna(subset=CH + ["COMP"])
X = df[CH].to_numpy(np.float32)
state = (df["COMP"].to_numpy() > 0.5).astype(np.int8)
n = len(X)
print(f"cleaned {n:,} rows; mode-A(COMP=1) share={state.mean():.4f}", flush=True)

# 全局恒定通道过滤（std≈0 的布尔/开关量保留但记录）
sd = X.std(0)
print("channel sd:", {c: round(float(s), 4) for c, s in zip(CH, sd)}, flush=True)

starts = np.arange(W - 1, n, STR, dtype=np.int64)
purity = np.empty(len(starts), np.float32)
for i, t in enumerate(starts):
    seg = state[t - W + 1: t + 1]
    purity[i] = max(seg.mean(), 1 - seg.mean())

cut1 = int(len(starts) * 0.70)
cut2 = int(len(starts) * 0.85)
split = np.zeros(len(starts), np.int8)
split[cut1:cut2] = 1
split[cut2:] = 2

os.makedirs(OUT, exist_ok=True)
np.savez_compressed(f"{OUT}/metropt3_clean.npz", X=X, state=state, channels=np.array(CH))
np.savez_compressed(f"{OUT}/metropt3_windows.npz", starts=starts, split=split, purity=purity)

summary = {
    "n_rows": int(n), "W": W, "STR": STR, "n_windows": int(len(starts)),
    "split_counts": [int((split == k).sum()) for k in (0, 1, 2)],
    "channels": CH,
    "modeA_share": float(state.mean()),
    "pure_rate": float((purity > 0.99).mean()),
}
print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
with open(f"{OUT}/metropt3_prep_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("PREP_DONE", flush=True)
