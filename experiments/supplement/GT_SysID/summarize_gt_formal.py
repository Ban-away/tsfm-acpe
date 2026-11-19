from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/logs_results")
OUT = ROOT / "GT_formal"
OUT.mkdir(exist_ok=True)
HISTORIES = [15, 30, 60, 120]
frames = []
for history in HISTORIES:
    frame = pd.read_csv(ROOT / f"GT_dynamic_h{history}" / "metrics_by_target_trajectory.csv")
    frame["history"] = history
    frames.append(frame)
data = pd.concat(frames, ignore_index=True)
data.to_csv(OUT / "all_metrics.csv", index=False)

pivot = data.pivot_table(index=["history", "target", "test_file"], columns="model", values="nrmse", aggfunc="mean").reset_index()
pivot["gain_no_driver"] = 1 - pivot["dynamic"] / pivot["no_driver"]
pivot["gain_shuffled"] = 1 - pivot["dynamic"] / pivot["shuffled"]
pivot["gain_static"] = 1 - pivot["dynamic"] / pivot["static"]
pivot.to_csv(OUT / "gains_by_history_target_trajectory.csv", index=False)

summary = pivot.groupby(["history", "target"]).agg(
    dynamic_nrmse_mean=("dynamic", "mean"),
    no_driver_nrmse_mean=("no_driver", "mean"),
    shuffled_nrmse_mean=("shuffled", "mean"),
    gain_no_driver_mean=("gain_no_driver", "mean"),
    gain_no_driver_std=("gain_no_driver", "std"),
    gain_no_driver_min=("gain_no_driver", "min"),
    gain_no_driver_max=("gain_no_driver", "max"),
    gain_shuffled_mean=("gain_shuffled", "mean"),
    gain_static_mean=("gain_static", "mean"),
    positive_trajectories=("gain_no_driver", lambda x: int((x > 0).sum())),
    n_trajectories=("gain_no_driver", "count"),
).reset_index()
summary.to_csv(OUT / "by_history_target.csv", index=False)
by_history = pivot.groupby("history").agg(
    dynamic_nrmse_mean=("dynamic", "mean"),
    no_driver_nrmse_mean=("no_driver", "mean"),
    shuffled_nrmse_mean=("shuffled", "mean"),
    gain_no_driver_mean=("gain_no_driver", "mean"),
    gain_shuffled_mean=("gain_shuffled", "mean"),
    gain_static_mean=("gain_static", "mean"),
).reset_index()
by_history.to_csv(OUT / "by_history.csv", index=False)

verdicts = []
for _, row in summary.iterrows():
    verdicts.append({
        "history": int(row.history), "target": row.target,
        "gain_no_driver_mean": row.gain_no_driver_mean,
        "gain_shuffled_mean": row.gain_shuffled_mean,
        "positive_trajectories": row.positive_trajectories,
        "n_trajectories": row.n_trajectories,
        "supported": bool(row.gain_no_driver_mean > 0 and row.gain_shuffled_mean > 0 and row.positive_trajectories >= 2),
    })
(OUT / "verdict.json").write_text(json.dumps({
    "by_history_target": verdicts,
    "note": "Three trajectories only. Per-trajectory mean/std/min/max are reported; no large-sample confidence claim.",
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(verdicts, ensure_ascii=False, indent=2))
print(by_history.to_string(index=False))
