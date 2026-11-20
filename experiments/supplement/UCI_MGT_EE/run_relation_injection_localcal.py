from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_dynamic import load_data
from run_relation_injection import apply_injection
from run_relation_injection_anchored import feature_at, fit_arx

OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE_injection_localcal"))
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]
LAG = 60


def predict_free(df, scaler, model, anchor):
    power = df.el_power.to_numpy(copy=True)
    voltage = df.input_voltage.to_numpy()
    forecast = power.copy()
    for t in range(anchor, len(df)):
        x = scaler.transform(feature_at(forecast, voltage, t))
        forecast[t] = model.predict(x)[0]
    return forecast


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    train = data[data.split == "train"]
    scaler, model = fit_arx(train)
    kinds = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]
    records, store, calibrations = [], {}, []
    for ex in TEST_IDS:
        test = data[data.experiment == ex]
        sequence_type = test.sequence_type.iloc[0]
        n = len(test)
        back = max(LAG, int(0.2 * n))
        calib_end = max(back + 300, int(0.4 * n))
        calib_forecast = predict_free(test, scaler, model, back)
        actual = test.el_power.to_numpy()
        residual = np.abs(actual[back:calib_end] - calib_forecast[back:calib_end])
        sigma = max(1.4826 * np.median(residual), 1e-6)
        theta = float(np.quantile(residual / sigma, 0.99))
        calibrations.append({"experiment": ex, "sigma": sigma, "theta": theta, "back": back, "calib_end": calib_end})

        anchor = max(LAG, int(0.6 * n))
        clean_forecast = predict_free(test, scaler, model, anchor)
        clean_scores = np.abs(actual - clean_forecast) / sigma
        for kind in kinds:
            injected = apply_injection(test, kind, anchor)
            forecast = predict_free(injected, scaler, model, anchor)
            observed = injected.el_power.to_numpy()
            scores = np.abs(observed - forecast) / sigma
            labels = np.zeros(len(scores), dtype=int) if kind == "clean" else (np.arange(len(scores)) >= anchor).astype(int)
            eval_scores = np.concatenate([scores, clean_scores]) if kind != "clean" else scores
            eval_labels = np.concatenate([labels, np.zeros(len(scores), dtype=int)]) if kind != "clean" else labels
            mask = np.ones(len(eval_scores), dtype=bool)
            mask[:anchor + 60] = False
            auc = roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            pr = average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            above = scores > theta
            above[:anchor] = False
            consecutive = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            detect = np.where(consecutive)[0]
            delay = int(detect[0] - anchor) if len(detect) else None
            records.append({
                "experiment": ex, "kind": kind, "sequence_type": sequence_type,
                "auc": auc, "pr_auc": pr,
                "fpr_clean_after_anchor": float(np.mean(clean_scores[anchor + 60:] > theta)) if kind == "clean" else None,
                "recall_after_washout": float(np.mean(scores[anchor + 60:] > theta)) if kind != "clean" else None,
                "detection_delay_seconds": delay, "theta": theta, "anchor": anchor,
            })
            store[f"ex{ex}_{kind}_scores"] = scores
            store[f"ex{ex}_{kind}_labels"] = labels
            store[f"ex{ex}_{kind}_forecast"] = forecast
            store[f"ex{ex}_{kind}_actual"] = observed
    (OUT / "calibration.json").write_text(json.dumps(calibrations, ensure_ascii=False, indent=2), encoding="utf-8")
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
        "next_action": "extend_to_aero_and_fdi" if anomaly.auc.median() >= 0.80 and clean.fpr_clean_after_anchor.max() <= 0.05 else "review_local_calibration_and_response_stability",
        "caveat": "Per-sequence normal calibration on early normal history; controlled relation anomalies only.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
