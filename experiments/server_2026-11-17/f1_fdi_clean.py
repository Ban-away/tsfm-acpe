# -*- coding: utf-8 -*-
"""f1_fdi_clean.py — FDI-Bench E1 Part A：清洗增益（零训练，CPU）

台账 §1.8 设定：清洗目标=传感器故障（obs vs truth 直接可评），
检测目标=性能退化（DETA*/CW*）。本脚本量化"清洗让 obs 多接近 truth"。

方法（全部仅用观测列，不得偷看 truth）：
  none      不清洗（对照）
  median5   滑动中位数 k=5（时域平滑）
  quantile  逐引擎逐通道 P1/P99 截断（论文 E1 同款）
  3sigma    逐引擎逐通道 ±3σ 截断
  winsor    逐引擎逐通道 P5/P95 截断（更强）

输出：每方法每通道 MSE(cleaned - truth) 及相对 none 的降幅。
"""
import numpy as np, pandas as pd, json, time, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pyarrow.parquet as pq

PATH = "/root/autodl-tmp/data/FDI-Bench/DS02/parquet/train.parquet"
OUT = "/root/autodl-tmp/logs_results/f1_fdi_clean.json"

t0 = time.time()
df = pq.read_table(PATH).to_pandas()
sensors = [c for c in df.columns if c.endswith("_obs")]
truths = [c.replace("_obs", "_truth") for c in sensors]
assert all(c in df.columns for c in truths), "truth 列缺失"
print(f"rows={len(df)} engines={df.engine_id.nunique()} sensors={len(sensors)}", flush=True)


def clean_median(x, k=5):
    return pd.Series(x).rolling(k, center=True, min_periods=1).median().values


def clean_clip(x, lo, hi):
    return np.clip(x, lo, hi)


results = {}
for si, (obs_c, tru_c) in enumerate(zip(sensors, truths)):
    obs_all = df[obs_c].values.astype(np.float64)
    tru_all = df[tru_c].values.astype(np.float64)
    mse_none = float(np.mean((obs_all - tru_all) ** 2))

    # 逐引擎清洗（避免跨引擎统计泄漏）
    variants = {"median5": [], "quantile": [], "3sigma": [], "winsor": []}
    for _, g in df.groupby("engine_id"):
        x = g[obs_c].values.astype(np.float64)
        variants["median5"].append(clean_median(x))
        variants["quantile"].append(clean_clip(x, np.quantile(x, 0.01), np.quantile(x, 0.99)))
        mu, sd = x.mean(), x.std() + 1e-12
        variants["3sigma"].append(clean_clip(x, mu - 3 * sd, mu + 3 * sd))
        variants["winsor"].append(clean_clip(x, np.quantile(x, 0.05), np.quantile(x, 0.95)))

    row = {"mse_none": mse_none, "mse_truth_scale": float(np.mean(tru_all ** 2)) + 1e-12}
    for m, parts in variants.items():
        c = np.concatenate(parts)
        row[f"mse_{m}"] = float(np.mean((c - tru_all) ** 2))
        row[f"gain_{m}"] = round(1 - row[f"mse_{m}"] / mse_none, 4)  # 正=有益
    results[obs_c] = row
    print(f"  {obs_c:12s} none={mse_none:.4g} median5 {row['gain_median5']:+.3f} "
          f"quantile {row['gain_quantile']:+.3f} 3sig {row['gain_3sigma']:+.3f} "
          f"winsor {row['gain_winsor']:+.3f}", flush=True)

# 汇总（各方法跨通道平均增益；注意各通道量纲差异大，同时给逐通道）
summary = {m: round(float(np.mean([r[f"gain_{m}"] for r in results.values()])), 4)
           for m in ["median5", "quantile", "3sigma", "winsor"]}
out = {"dataset": "FDI-Bench DS02 train (140 engines x 200 cycles)",
       "eval": "MSE(cleaned - truth)，逐引擎清洗防泄漏",
       "summary_mean_gain": summary, "per_sensor": results, "time_s": round(time.time() - t0, 1)}
print("SUMMARY(mean gain over sensors):", summary, flush=True)
with open(OUT, "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f"Saved: {OUT}", flush=True)
