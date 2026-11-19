from pathlib import Path
import json
import pandas as pd

ROOT = Path(r"D:\d\weixw\Documents\deepseek-harness\default-workspace\gt_dynamic_all")
frame = pd.read_csv(ROOT / "metrics_by_target_trajectory.csv")
pivot = frame.pivot_table(index=["test_file", "target"], columns="model", values="nrmse", aggfunc="mean").reset_index()
pivot["gain_no_driver"] = 1 - pivot["dynamic"] / pivot["no_driver"]
pivot["gain_shuffled"] = 1 - pivot["dynamic"] / pivot["shuffled"]
pivot["gain_static"] = 1 - pivot["dynamic"] / pivot["static"]
pivot.to_csv(ROOT / "gains_by_file_target.csv", index=False)
summary = pivot.groupby("test_file").agg(
    dynamic_nrmse_mean=("dynamic", "mean"),
    no_driver_nrmse_mean=("no_driver", "mean"),
    shuffled_nrmse_mean=("shuffled", "mean"),
    gain_no_driver_mean=("gain_no_driver", "mean"),
    gain_shuffled_mean=("gain_shuffled", "mean"),
    gain_static_mean=("gain_static", "mean"),
    positive_targets=("gain_no_driver", lambda x: int((x > 0).sum())),
    n_targets=("gain_no_driver", "count"),
).reset_index()
summary.to_csv(ROOT / "by_file.csv", index=False)
by_target = pivot.groupby("target").agg(
    gain_no_driver_mean=("gain_no_driver", "mean"),
    gain_shuffled_mean=("gain_shuffled", "mean"),
    gain_static_mean=("gain_static", "mean"),
    positive_files=("gain_no_driver", lambda x: int((x > 0).sum())),
    n_files=("gain_no_driver", "count"),
).reset_index()
by_target.to_csv(ROOT / "by_target.csv", index=False)
print(summary.to_string(index=False))
print("\n=== BY TARGET ===")
print(by_target.to_string(index=False))
(ROOT / "verdict.json").write_text(json.dumps({
    "mean_dynamic_gain": float(pivot.gain_no_driver.mean()),
    "positive_file_fraction": float((summary.gain_no_driver_mean > 0).mean()),
    "note": "Dynamic gains vary by file and target; the 36% mean is not a universal effect.",
}, ensure_ascii=False, indent=2), encoding="utf-8")
