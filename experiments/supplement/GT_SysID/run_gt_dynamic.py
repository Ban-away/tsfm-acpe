from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.getenv("GT_ROOT", "/root/autodl-tmp/data/GT-SysID"))
OUT = Path(os.getenv("GT_OUT", "/root/autodl-tmp/logs_results/GT_dynamic"))
FILES = os.getenv("GT_FILES", "687200104111158_out.mat,687200104111637_out.mat,687200104120604_out.mat").split(",")
DRIVERS = ["PLA", "Mach", "Alt", "Pamb", "Tamb", "VBV", "VAFN"]
TARGETS = ["N1", "N2", "T45", "Wf", "Fnet"]
HISTORY = [int(x) for x in os.getenv("GT_HISTORY", "1,5,15,30,60").split(",")]
STRIDE = 10


def load_file(name):
    mat = loadmat(ROOT / name, squeeze_me=True, struct_as_record=False)
    df = pd.DataFrame({key: np.asarray(mat[key]).squeeze()[::STRIDE] for key in DRIVERS + TARGETS})
    df["time"] = np.asarray(mat["time"]).squeeze()[::STRIDE]
    return df


def features(df, target, mode):
    y = df[target].to_numpy()
    driver = df[DRIVERS].to_numpy()
    if mode == "shuffled":
        driver = np.random.default_rng(42).permutation(driver)
    rows, targets = [], []
    for i in range(max(HISTORY), len(df)):
        row = []
        for lag in HISTORY:
            row.append(y[i - lag])
            if mode == "static":
                row.extend(driver[i])
            elif mode != "no_driver":
                row.extend(driver[i - lag])
        rows.append(row)
        targets.append(y[i])
    return np.asarray(rows), np.asarray(targets), y[max(HISTORY):]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    datasets = {name: load_file(name) for name in FILES}
    modes = ["no_driver", "static", "dynamic", "shuffled"]
    records = []
    store = {}
    for target in TARGETS:
        for test_name in FILES:
            train = pd.concat([datasets[name] for name in FILES if name != test_name], ignore_index=True)
            test = datasets[test_name]
            for mode in modes:
                x, y, actual = features(train, target, mode)
                scaler = StandardScaler()
                x = scaler.fit_transform(x)
                model = Ridge(alpha=1.0, solver="lsqr")
                model.fit(x, y)
                xt, yt, actual_test = features(test, target, mode)
                pred = model.predict(scaler.transform(xt))
                error = actual_test - pred
                rmse = float(np.sqrt(np.mean(error ** 2)))
                nrmse = float(rmse / max(actual_test.std(), 1e-9))
                records.append({
                    "target": target, "test_file": test_name, "model": mode,
                    "rmse": rmse, "nrmse": nrmse,
                    "mae": float(np.mean(np.abs(error))),
                    "r2": float(1 - np.sum(error ** 2) / max(np.sum((actual_test - actual_test.mean()) ** 2), 1e-12)),
                })
                store[f"{target}_{test_name}_{mode}_actual"] = actual_test
                store[f"{target}_{test_name}_{mode}_pred"] = pred
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_target_trajectory.csv", index=False)
    np.savez_compressed(OUT / "predictions.npz", **store)
    summary = frame.groupby("model").agg(
        nrmse_mean=("nrmse", "mean"), nrmse_std=("nrmse", "std"),
        mae_mean=("mae", "mean"), r2_mean=("r2", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    dynamic = summary[summary.model == "dynamic"].iloc[0]
    no_driver = summary[summary.model == "no_driver"].iloc[0]
    shuffled = summary[summary.model == "shuffled"].iloc[0]
    verdict = {
        "dynamic_nrmse_improvement_over_no_driver": float(1 - dynamic.nrmse_mean / no_driver.nrmse_mean),
        "dynamic_nrmse_improvement_over_shuffled": float(1 - dynamic.nrmse_mean / shuffled.nrmse_mean),
        "dynamic_nrmse_mean": float(dynamic.nrmse_mean),
        "next_action": "review_aero_sensor_model_pairing" if dynamic.nrmse_mean < no_driver.nrmse_mean and dynamic.nrmse_mean < shuffled.nrmse_mean else "review_dynamic_feature_roles",
        "caveat": "Normal trajectory system identification only; no fault labels or detection metrics.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
