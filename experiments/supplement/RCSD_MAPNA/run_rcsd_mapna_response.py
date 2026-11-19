from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

OUT = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace\rcsd_mapna_response")
RCSD = Path(r"D:\Development\paper\data\second\RCSD-1YD_炼厂压缩机汽轮机\Centrifugal compressor _2022.xlsx")
MAPNA = Path(r"D:\Development\paper\data\second\MAPNA_燃机LPT排气温度\LPT EGT 15apr to 22 sep.xlsx")
TARGETS = ["75TI827.pv", "75SI865R.pv"]


def split_frame(df):
    n = len(df)
    return df.iloc[:int(0.70 * n)], df.iloc[int(0.70 * n):int(0.85 * n)], df.iloc[int(0.85 * n):]


def fit_predict(train, test, features, target):
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features].to_numpy(dtype=float))
    model = Ridge(alpha=1.0).fit(x_train, train[target].to_numpy(dtype=float))
    pred = model.predict(scaler.transform(test[features].to_numpy(dtype=float)))
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    rcsd = pd.read_excel(RCSD)
    numeric = [c for c in rcsd.columns if c != "Timestamp"]
    train, val, test = split_frame(rcsd)
    for target in TARGETS:
        features = [c for c in numeric if c != target]
        val_pred = fit_predict(train, val, features, target)
        test_pred = fit_predict(train, test, features, target)
        for split_name, split, pred in [("val", val, val_pred), ("test", test, test_pred)]:
            actual = split[target].to_numpy(dtype=float)
            error = actual - pred
            rows.append({
                "dataset": "RCSD", "target": target, "split": split_name,
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "r2": float(1 - np.sum(error ** 2) / max(np.sum((actual - actual.mean()) ** 2), 1e-12)),
                "residual_median": float(np.median(error)),
            })
    mapna = pd.read_excel(MAPNA)
    target = "Mean value of LPT EGT (°C) ValueY"
    values = mapna[target].to_numpy(dtype=float)
    max_lag = 48
    x, y = [], []
    for t in range(max_lag, len(values)):
        x.append([values[t - lag] for lag in [1, 2, 6, 12, 24, 48]])
        y.append(values[t])
    x, y = np.asarray(x), np.asarray(y)
    n = len(y)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    scaler = StandardScaler()
    model = Ridge(alpha=1.0).fit(scaler.fit_transform(x[:i1]), y[:i1])
    for split_name, start, end in [("val", i1, i2), ("test", i2, n)]:
        pred = model.predict(scaler.transform(x[start:end]))
        actual = y[start:end]
        error = actual - pred
        rows.append({
            "dataset": "MAPNA", "target": target, "split": split_name,
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / max(np.sum((actual - actual.mean()) ** 2), 1e-12)),
            "residual_median": float(np.median(error)),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "response_metrics.csv", index=False)
    summary = frame[frame.split == "test"].to_dict(orient="records")
    (OUT / "verdict.json").write_text(json.dumps({
        "test_metrics": summary,
        "note": "RCSD uses contemporaneous multivariate responses; MAPNA is univariate AR only. No fault labels or full-cycle claims.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
