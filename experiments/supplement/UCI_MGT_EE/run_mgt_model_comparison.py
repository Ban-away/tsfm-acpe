from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from run_dynamic import load_data
from run_relation_injection import apply_injection
from run_relation_injection_anchored import feature_at, fit_arx

OUT = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace\mgt_model_comparison")
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]
LAGS = [1, 2, 3, 5, 10, 20, 30, 40, 50, 60]
KINDS = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]


def fit_narx(train):
    x, y = [], []
    for _, group in train.groupby("experiment"):
        power = group.el_power.to_numpy()
        voltage = group.input_voltage.to_numpy()
        for t in range(60, len(group)):
            x.append(feature_at(power, voltage, t).squeeze())
            y.append(power[t])
    poly = PolynomialFeatures(degree=2, include_bias=False)
    scaler = StandardScaler()
    model = Ridge(alpha=10.0).fit(scaler.fit_transform(poly.fit_transform(np.asarray(x))), np.asarray(y))
    return poly, scaler, model


def predict_narx(df, poly, scaler, model, anchor):
    power = df.el_power.to_numpy(copy=True)
    voltage = df.input_voltage.to_numpy()
    forecast = power.copy()
    for t in range(anchor, len(df)):
        x = poly.transform(feature_at(forecast, voltage, t))
        pred = float(model.predict(scaler.transform(x))[0])
        if not np.isfinite(pred) or abs(pred) > 1e6:
            pred = forecast[t - 1]
        forecast[t] = np.clip(pred, -1e6, 1e6)
    return forecast


def fit_kalman(train):
    coefficients = []
    for _, group in train.groupby("experiment"):
        a = group.input_voltage.to_numpy()
        y = group.el_power.to_numpy()
        x = np.c_[np.ones(len(a) - 1), np.diff(a)]
        dy = np.diff(y)
        coefficients.append(np.linalg.lstsq(x, dy, rcond=None)[0])
    intercept, beta = np.mean(coefficients, axis=0)
    return float(intercept), float(beta), 1.0, 10.0


def predict_kalman(df, params, anchor):
    intercept, beta, q, r = params
    a = df.input_voltage.to_numpy()
    y = df.el_power.to_numpy()
    state = y[0] - intercept - beta * a[0]
    covariance = 10.0
    forecast = y.copy()
    for t in range(1, len(df)):
        state = state + intercept
        covariance += q
        prediction = state + beta * a[t]
        if t < anchor:
            innovation = y[t] - prediction
            gain = covariance / (covariance + r)
            state += gain * innovation
            covariance *= (1 - gain)
        forecast[t] = state + beta * a[t]
    return forecast


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    train = data[data.split == "train"]
    scaler, arx = fit_arx(train)
    poly, narx_scaler, narx = fit_narx(train)
    kalman = fit_kalman(train)
    records = []
    for experiment in TEST_IDS:
        test = data[data.experiment == experiment].reset_index(drop=True)
        anchor = max(60, int(0.6 * len(test)))
        for model_name in ["arx", "narx", "kalman"]:
            clean = predict_narx(test, poly, narx_scaler, narx, anchor) if model_name == "narx" else predict_kalman(test, kalman, anchor) if model_name == "kalman" else predict_free(test, scaler, arx, anchor)
            clean_scores = np.abs(test.el_power.to_numpy() - clean)
            calib_start = max(60, int(0.2 * len(test)))
            calib_end = max(calib_start + 60, int(0.4 * len(test)))
            calib = predict_narx(test, poly, narx_scaler, narx, calib_start) if model_name == "narx" else predict_kalman(test, kalman, calib_start) if model_name == "kalman" else predict_free(test, scaler, arx, calib_start)
            calib_scores = np.abs(test.el_power.to_numpy() - calib)
            sigma = max(1.4826 * np.median(calib_scores[calib_start:calib_end]), 1e-6)
            theta = float(np.quantile(calib_scores[calib_start:calib_end] / sigma, 0.99))
            for kind in KINDS:
                injected = apply_injection(test, kind, anchor)
                if model_name == "narx":
                    forecast = predict_narx(injected, poly, narx_scaler, narx, anchor)
                elif model_name == "kalman":
                    forecast = predict_kalman(injected, kalman, anchor)
                else:
                    forecast = predict_free(injected, scaler, arx, anchor)
                scores = np.abs(injected.el_power.to_numpy() - forecast) / sigma
                clean_norm = clean_scores / sigma
                labels = np.zeros(len(scores), dtype=int) if kind == "clean" else (np.arange(len(scores)) >= anchor).astype(int)
                eval_scores = np.r_[scores, clean_norm]
                eval_labels = np.r_[labels, np.zeros(len(clean_norm), dtype=int)]
                mask = np.ones(len(eval_scores), dtype=bool)
                mask[:anchor + 60] = False
                records.append({
                    "model": model_name, "experiment": experiment, "kind": kind,
                    "auc": roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None,
                    "pr_auc": average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None,
                    "fpr": float(np.mean(clean_norm[anchor + 60:] > theta)) if kind == "clean" else None,
                    "recall": float(np.mean(scores[anchor + 60:] > theta)) if kind != "clean" else None,
                    "normal_rmse": float(np.sqrt(np.mean((test.el_power.to_numpy()[anchor:] - clean[anchor:]) ** 2))),
                })
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_model_experiment_kind.csv", index=False)
    summary = frame.groupby("model").agg(
        auc_median=("auc", "median"), pr_auc_median=("pr_auc", "median"),
        fpr_max=("fpr", "max"), recall_median=("recall", "median"),
        normal_rmse_mean=("normal_rmse", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps({
        "summary": summary.to_dict(orient="records"),
        "note": "Same anchored free-run protocol and per-sequence local calibration for ARX, NARX and a simplified scalar state-space model.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


def predict_free(df, scaler, model, anchor):
    power = df.el_power.to_numpy(copy=True)
    voltage = df.input_voltage.to_numpy()
    forecast = power.copy()
    for t in range(anchor, len(df)):
        x = scaler.transform(feature_at(forecast, voltage, t))
        forecast[t] = model.predict(x)[0]
    return forecast


if __name__ == "__main__":
    main()
