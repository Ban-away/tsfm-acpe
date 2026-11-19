from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(r"D:\Development\paper\data\main\Independent_GasTurbine_5.68MW_2017H2")
OUT = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace\independent_response")
DRIVERS = ["Compressor inlet air temp. (T1)", "Gas fuel flow", "Gas fuel pressure 1", "Frequency"]
RESPONSES = [
    "Real power",
    "Turbine temperature T5 #1",
    "Turbine Exhaust temperature T7 (Average)",
    "Turbine vibration 1 X",
    "Turbine vibration 1 Y",
    "Generator DE bearing temperature",
]


def features(df, drivers, shuffle=False):
    values = df[drivers].to_numpy(dtype=float)
    if shuffle:
        values = np.random.default_rng(42).permutation(values)
    return values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(ROOT / "Revised_Data_Turbine.xlsx", sheet_name="Filtered")
    df = df[(df["Gas fuel flow"] > 0) & (df["Real power"] > 0)].reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * 0.70), int(n * 0.85)
    train, val, test = df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]
    rows = []
    for response in RESPONSES:
        for model_name in ["baseline", "linear", "quadratic", "shuffled"]:
            for split_name, split in [("val", val), ("test", test)]:
                if model_name == "baseline":
                    pred = np.full(len(split), train[response].mean())
                else:
                    shuffle = model_name == "shuffled"
                    poly = PolynomialFeatures(degree=2 if model_name == "quadratic" else 1, include_bias=False)
                    scaler = StandardScaler()
                    x_train = scaler.fit_transform(poly.fit_transform(features(train, DRIVERS, shuffle)))
                    model = Ridge(alpha=1.0)
                    model.fit(x_train, train[response].to_numpy())
                    pred = model.predict(scaler.transform(poly.transform(features(split, DRIVERS, shuffle))))
                actual = split[response].to_numpy()
                error = actual - pred
                rows.append({
                    "response": response, "model": model_name, "split": split_name,
                    "rmse": float(np.sqrt(np.mean(error ** 2))),
                    "mae": float(np.mean(np.abs(error))),
                    "r2": float(1 - np.sum(error ** 2) / max(np.sum((actual - actual.mean()) ** 2), 1e-12)),
                })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "response_metrics.csv", index=False)
    summary = frame[frame.split == "test"].groupby("model").agg(
        rmse_mean=("rmse", "mean"), r2_mean=("r2", "mean"),
        r2_min=("r2", "min"), r2_max=("r2", "max"),
    ).reset_index()
    summary.to_csv(OUT / "response_summary.csv", index=False)

    drift = []
    for response in RESPONSES:
        poly = PolynomialFeatures(degree=2, include_bias=False)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(poly.fit_transform(features(train, DRIVERS)))
        model = Ridge(alpha=1.0).fit(x_train, train[response].to_numpy())
        val_pred = model.predict(scaler.transform(poly.transform(features(val, DRIVERS))))
        test_pred = model.predict(scaler.transform(poly.transform(features(test, DRIVERS))))
        val_error = val[response].to_numpy() - val_pred
        test_error = test[response].to_numpy() - test_pred
        sigma = max(1.4826 * np.median(np.abs(val_error - np.median(val_error))), 1e-6)
        centered_val = np.abs(val_error - np.median(val_error)) / sigma
        p95 = float(np.quantile(centered_val, 0.95))
        p99 = float(np.quantile(centered_val, 0.99))
        test_scaled_error = np.abs(test_error - np.median(val_error)) / sigma
        drift.append({
            "response": response,
            "val_residual_median": float(np.median(val_error)),
            "test_residual_median": float(np.median(test_error)),
            "test_exceed_p95_rate": float(np.mean(test_scaled_error > p95)),
            "test_exceed_p99_rate": float(np.mean(test_scaled_error > p99)),
        })
    drift_df = pd.DataFrame(drift)
    drift_df.to_csv(OUT / "period_drift.csv", index=False)
    verdict = {
        "filtered_rows_used": n,
        "quadratic_r2_mean": float(summary[summary.model == "quadratic"].r2_mean.iloc[0]),
        "linear_r2_mean": float(summary[summary.model == "linear"].r2_mean.iloc[0]),
        "baseline_r2_mean": float(summary[summary.model == "baseline"].r2_mean.iloc[0]),
        "shuffled_r2_mean": float(summary[summary.model == "shuffled"].r2_mean.iloc[0]),
        "unsupervised_response_supported": bool(summary[summary.model == "quadratic"].r2_mean.iloc[0] > summary[summary.model == "baseline"].r2_mean.iloc[0] and summary[summary.model == "quadratic"].r2_mean.iloc[0] > summary[summary.model == "shuffled"].r2_mean.iloc[0]),
        "caveat": "Hour_Time has no absolute date. Evaluation uses ordered relative-hour splits and is not a fault-detection metric.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))
    print(drift_df.to_string(index=False))


if __name__ == "__main__":
    main()
