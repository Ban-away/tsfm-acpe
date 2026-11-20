from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.getenv("AERO_ROOT", "/root/autodl-tmp/data/AeroEngine_GasPath_Diagnosis/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/Benchmark Data Set for Gas Path Diagnosis of Gas Turbine Engines/EngineA"))
OUT = Path(os.getenv("AERO_OUT", "/root/autodl-tmp/logs_results/Aero_pair_residual"))
PAIRS = [(1, 2), (3, 4), (17, 18), (19, 20), (23, 24), (25, 26)]
FAULTS = ["FanFault", "HPCFault", "HPTFault", "LPTFault"]


def read_file(path):
    df = pd.read_csv(path, header=None, sep=",", skipinitialspace=True)
    values = df.to_numpy(dtype=float)
    sensor = values[:, [a - 1 for a, _ in PAIRS]]
    model = values[:, [b - 1 for _, b in PAIRS]]
    residual = sensor - model
    valid = np.isfinite(residual).all(axis=1)
    return residual[valid]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for noise in ["Noise0", "Noise2"]:
        train_residuals = np.concatenate([
            read_file(ROOT / "FlightTrajectoryForTraining" / noise / f"TrainNonFault{temp}.txt")
            for temp in [-15, 0, 30]
        ])
        center = np.median(train_residuals, axis=0)
        scale = np.maximum(1.4826 * np.median(np.abs(train_residuals - center), axis=0), 1e-6)
        val_path = ROOT / "FlightTrajectoryForTraining" / noise / "TrainNonFault15.txt"
        val_scores = np.mean(np.abs(read_file(val_path) - center) / scale, axis=1)
        theta = float(np.quantile(val_scores, 0.99))
        test_dir = ROOT / "FlightTrajectoryForTesting" / noise
        normal_scores = np.concatenate([
            np.mean(np.abs(read_file(test_dir / f"TestNonFaultRandTemp{i}.txt") - center) / scale, axis=1)
            for i in [1, 2]
        ])
        for fault in FAULTS:
            fault_scores = np.concatenate([
                np.mean(np.abs(read_file(test_dir / f"Test{fault}RandTemp{i}.txt") - center) / scale, axis=1)
                for i in [1, 2]
            ])
            y = np.concatenate([np.zeros(len(normal_scores), dtype=int), np.ones(len(fault_scores), dtype=int)])
            scores = np.concatenate([normal_scores, fault_scores])
            records.append({
                "noise": noise, "fault": fault,
                "auc": roc_auc_score(y, scores),
                "pr_auc": average_precision_score(y, scores),
                "fpr_at_val_p99": float(np.mean(normal_scores > theta)),
                "recall_at_val_p99": float(np.mean(fault_scores > theta)),
                "normal_mean": float(normal_scores.mean()),
                "fault_mean": float(fault_scores.mean()),
                "theta": theta,
            })
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_fault_noise.csv", index=False)
    summary = frame.groupby("noise").agg(
        auc_mean=("auc", "mean"), pr_auc_mean=("pr_auc", "mean"),
        fpr_mean=("fpr_at_val_p99", "mean"), recall_mean=("recall_at_val_p99", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    verdict = {
        "mean_window_auc_by_noise": summary.to_dict(orient="records"),
        "next_action": "pair_residual_supported" if summary.auc_mean.mean() >= 0.85 else "review_pair_residual_robustness",
        "caveat": "Direct SENSOR/MODEL residual; no model training and no causal claim.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
