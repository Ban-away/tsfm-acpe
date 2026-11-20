from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline

DATA = Path(os.getenv("MGT_DATA", "/root/autodl-tmp/data/UCI_MGT_EE"))
OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE_chronos2"))
MODEL_PATH = os.getenv("CHRONOS2_MODEL", "/root/autodl-tmp/models/amazon/chronos-2")
CONTEXT = int(os.getenv("MGT_CONTEXT", "512"))
POINTS_PER_EXPERIMENT = int(os.getenv("MGT_POINTS", "200"))
BATCH_SIZE = int(os.getenv("MGT_BATCH", "32"))
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]
RECTANGULAR = {1, 20, 21, 4}


def metrics(y, pred):
    err = y - pred
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)),
    }


def build_tasks(df, indices, mode, seed=42):
    power = df.el_power.to_numpy()
    voltage = df.input_voltage.to_numpy()
    if mode == "shuffled":
        voltage = np.random.default_rng(seed).permutation(voltage)
    tasks = []
    for t in indices:
        start = max(0, t - CONTEXT)
        history_p = power[start:t]
        history_v = voltage[start:t]
        task = {"target": history_p}
        if mode != "target_only":
            task["past_covariates"] = {"input_voltage": history_v}
            task["future_covariates"] = {"input_voltage": voltage[t:t + 1]}
        tasks.append(task)
    return tasks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline = Chronos2Pipeline.from_pretrained(MODEL_PATH, local_files_only=True)
    if torch.cuda.is_available():
        pipeline.model.to("cuda")
    torch.set_float32_matmul_precision("high")
    all_metrics = []
    prediction_store = {}
    for ex in TRAIN_IDS + TEST_IDS:
        split = "train" if ex in TRAIN_IDS else "test"
        df = pd.read_csv(DATA / split / f"ex_{ex}.csv")
        n = len(df)
        indices = np.unique(np.linspace(CONTEXT, n - 1, min(POINTS_PER_EXPERIMENT, n - CONTEXT), dtype=int))
        for mode in ["conditional", "target_only", "shuffled"]:
            tasks = build_tasks(df, indices, mode)
            outputs = []
            for start in range(0, len(tasks), BATCH_SIZE):
                batch = tasks[start:start + BATCH_SIZE]
                with torch.inference_mode():
                    result = pipeline.predict(batch, prediction_length=1, batch_size=len(batch), context_length=CONTEXT)
                for tensor in result:
                    outputs.append(tensor.detach().cpu().numpy()[0, :, 0])
            quantiles = np.asarray(outputs)
            median = quantiles[:, 10]
            actual = df.el_power.to_numpy()[indices]
            row = metrics(actual, median)
            row.update({
                "experiment": ex, "split": split, "mode": mode,
                "sequence_type": "rectangular" if ex in RECTANGULAR else "continuous",
                "n": len(actual), "context": CONTEXT,
                "coverage_90": float(np.mean((actual >= quantiles[:, 1]) & (actual <= quantiles[:, 19]))),
                "coverage_95": float(np.mean((actual >= quantiles[:, 0]) & (actual <= quantiles[:, 20]))),
                "interval_width_95": float(np.mean(quantiles[:, 20] - quantiles[:, 0])),
            })
            all_metrics.append(row)
            prediction_store[f"{mode}_ex{ex}_actual"] = actual
            prediction_store[f"{mode}_ex{ex}_median"] = median
            prediction_store[f"{mode}_ex{ex}_quantiles"] = quantiles
            prediction_store[f"{mode}_ex{ex}_indices"] = indices
            print(json.dumps(row), flush=True)
    frame = pd.DataFrame(all_metrics)
    frame.to_csv(OUT / "metrics_by_experiment.csv", index=False)
    np.savez_compressed(OUT / "predictions.npz", **prediction_store)
    summary = frame.groupby("mode").agg(
        rmse_mean=("rmse", "mean"), mae_mean=("mae", "mean"),
        r2_mean=("r2", "mean"), coverage_90=("coverage_90", "mean"),
        interval_width_95=("interval_width_95", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    conditional = frame[frame["mode"] == "conditional"].rmse.mean()
    target_only = frame[frame["mode"] == "target_only"].rmse.mean()
    shuffled = frame[frame["mode"] == "shuffled"].rmse.mean()
    verdict = {
        "conditional_rmse": conditional,
        "target_only_rmse": target_only,
        "shuffled_rmse": shuffled,
        "improvement_over_target_only": 1 - conditional / target_only,
        "improvement_over_shuffled": 1 - conditional / shuffled,
        "note": "Zero-shot conditional prediction evaluates independent covariate value, not direct causality or fault detection.",
    }
    verdict["zero_shot_supported"] = verdict["improvement_over_target_only"] > 0 and verdict["improvement_over_shuffled"] > 0
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
