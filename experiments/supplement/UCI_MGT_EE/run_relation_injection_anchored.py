from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from run_dynamic import load_data, lag_values, make_xy
from run_relation_injection import apply_injection

OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE_injection_rolling"))
LAG = 60
HORIZON = 60
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]


def feature_at(power, voltage, t):
    features = []
    for p in lag_values(LAG):
        features.extend([power[t - p], voltage[t - p]])
    for w in [5, 15, 60]:
        if w <= LAG:
            features.extend([power[t - w:t].mean(), voltage[t - w:t].mean()])
    return np.asarray(features).reshape(1, -1)


def fit_arx(train):
    x, y, _, _, _ = make_xy(train, LAG, True)
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    model = Ridge(alpha=1.0)
    model.fit(x, y)
    return scaler, model


def predict_anchored(df, scaler, model, anchor):
    power = df.el_power.to_numpy(copy=True)
    voltage = df.input_voltage.to_numpy()
    forecast = power.copy()
    for start in range(anchor, len(df), HORIZON):
        end = min(start + HORIZON, len(df))
        if start > anchor:
            forecast = power.copy()
        for t in range(start, end):
            x = scaler.transform(feature_at(forecast, voltage, t))
            forecast[t] = model.predict(x)[0]
    return forecast


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    train = data[data.split == "train"]
    scaler, model = fit_arx(train)

    validation_scores = {"rectangular": [], "continuous": []}
    for holdout in TRAIN_IDS:
        valid = data[(data.split == "train") & (data.experiment == holdout)]
        valid_scaler, valid_model = fit_arx(data[(data.split == "train") & (data.experiment != holdout)])
        anchor = max(LAG, int(0.6 * len(valid)))
        forecast = predict_anchored(valid, valid_scaler, valid_model, anchor)
        actual = valid.el_power.to_numpy()
        score = np.abs(actual[anchor:] - forecast[anchor:])
        validation_scores[valid.sequence_type.iloc[0]].extend(score.tolist())
    sigma = {k: max(1.4826 * np.median(v), 1e-6) for k, v in validation_scores.items()}
    theta = {k: float(np.quantile(np.asarray(validation_scores[k]) / sigma[k], 0.99)) for k in sigma}
    (OUT / "calibration.json").write_text(json.dumps({"sigma": sigma, "theta_p99": theta}, indent=2), encoding="utf-8")

    kinds = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]
    records = []
    store = {}
    for ex in TEST_IDS:
        test = data[data.experiment == ex]
        sequence_type = test.sequence_type.iloc[0]
        anchor = max(LAG, int(0.6 * len(test)))
        clean_forecast = predict_anchored(test, scaler, model, anchor)
        clean_actual = test.el_power.to_numpy()
        clean_scores = np.abs(clean_actual - clean_forecast) / sigma[sequence_type]
        for kind in kinds:
            injected = apply_injection(test, kind, anchor)
            forecast = predict_anchored(injected, scaler, model, anchor)
            actual = injected.el_power.to_numpy()
            scores = np.abs(actual - forecast) / sigma[sequence_type]
            labels = np.zeros(len(scores), dtype=int) if kind == "clean" else (np.arange(len(scores)) >= anchor).astype(int)
            eval_scores = np.concatenate([scores, clean_scores]) if kind != "clean" else scores
            eval_labels = np.concatenate([labels, np.zeros(len(scores), dtype=int)]) if kind != "clean" else labels
            mask = np.ones(len(eval_scores), dtype=bool)
            mask[:anchor + 60] = False
            auc = roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            pr = average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            above = scores > theta[sequence_type]
            post_above = above.copy()
            post_above[:anchor] = False
            consecutive = np.convolve(post_above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            detect_indices = np.where(consecutive)[0]
            delay = int(detect_indices[0] - anchor) if len(detect_indices) else None
            records.append({
                "experiment": ex, "kind": kind, "sequence_type": sequence_type,
                "auc": auc, "pr_auc": pr,
                "fpr_clean_after_anchor": float(np.mean(clean_scores[anchor + 60:] > theta[sequence_type])) if kind == "clean" else None,
                "recall_after_washout": float(np.mean(scores[anchor + 60:] > theta[sequence_type])) if kind != "clean" else None,
                "detection_delay_seconds": delay,
                "theta": theta[sequence_type], "anchor": anchor,
            })
            store[f"ex{ex}_{kind}_scores"] = scores
            store[f"ex{ex}_{kind}_labels"] = labels
            store[f"ex{ex}_{kind}_forecast"] = forecast
            store[f"ex{ex}_{kind}_actual"] = actual
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_experiment.csv", index=False)
    np.savez_compressed(OUT / "scores.npz", **store)
    summary = frame.groupby("kind").agg(
        auc_mean=("auc", "mean"), pr_auc_mean=("pr_auc", "mean"),
        recall_mean=("recall_after_washout", "mean"),
        fpr_clean=("fpr_clean_after_anchor", "mean"),
        delay_median=("detection_delay_seconds", "median"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    anomaly = frame[frame.kind != "clean"]
    clean = frame[frame.kind == "clean"]
    verdict = {
        "median_anomaly_auc": float(anomaly.auc.median()),
        "median_anomaly_pr_auc": float(anomaly.pr_auc.median()),
        "clean_fpr_max": float(clean.fpr_clean_after_anchor.max()),
        "next_action": "extend_to_aero_and_fdi" if anomaly.auc.median() >= 0.80 and clean.fpr_clean_after_anchor.max() <= 0.05 else "review_anchored_forecast_stability_before_multivariate",
        "caveat": "Anchored counterfactual forecast with true control input; controlled relation anomalies only.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
