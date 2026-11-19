from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_dynamic import load_data
from run_relation_injection import apply_injection
from run_relation_injection_anchored import feature_at, fit_arx

OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE_formal_calibration"))
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]
LAG = 60
KINDS = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]
WINDOWS = [0.1, 0.2, 0.3]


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

    inductive_scores = {"rectangular": [], "continuous": []}
    for holdout in TRAIN_IDS:
        valid = data[(data.split == "train") & (data.experiment == holdout)]
        valid_scaler, valid_model = fit_arx(data[(data.split == "train") & (data.experiment != holdout)])
        anchor = max(LAG, int(0.6 * len(valid)))
        forecast = predict_free(valid, valid_scaler, valid_model, anchor)
        actual = valid.el_power.to_numpy()
        inductive_scores[valid.sequence_type.iloc[0]].extend(np.abs(actual[anchor:] - forecast[anchor:]).tolist())
    inductive_sigma = {k: max(1.4826 * np.median(v), 1e-6) for k, v in inductive_scores.items()}
    inductive_theta = {k: float(np.quantile(np.asarray(inductive_scores[k]) / inductive_sigma[k], 0.99)) for k in inductive_sigma}
    (OUT / "inductive_calibration.json").write_text(json.dumps({"sigma": inductive_sigma, "theta": inductive_theta}, indent=2), encoding="utf-8")

    records = []
    store = {}
    for mode, window in [("inductive", None)] + [("deployment", w) for w in WINDOWS]:
        for ex in TEST_IDS:
            test = data[data.experiment == ex]
            sequence_type = test.sequence_type.iloc[0]
            n = len(test)
            anchor = max(LAG, int(0.6 * n))
            if mode == "inductive":
                sigma = inductive_sigma[sequence_type]
                theta = inductive_theta[sequence_type]
                back, calib_end = None, None
            else:
                back = max(LAG, int(0.2 * n))
                calib_end = min(anchor, int(back + window * n))
                calib_forecast = predict_free(test, scaler, model, back)
                actual = test.el_power.to_numpy()
                residual = np.abs(actual[back:calib_end] - calib_forecast[back:calib_end])
                sigma = max(1.4826 * np.median(residual), 1e-6)
                theta = float(np.quantile(residual / sigma, 0.99))
            clean_forecast = predict_free(test, scaler, model, anchor)
            clean_actual = test.el_power.to_numpy()
            clean_scores = np.abs(clean_actual - clean_forecast) / sigma
            for kind in KINDS:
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
                    "mode": mode, "window": window, "experiment": ex, "kind": kind,
                    "sequence_type": sequence_type, "auc": auc, "pr_auc": pr,
                    "fpr_clean_after_anchor": float(np.mean(clean_scores[anchor + 60:] > theta)) if kind == "clean" else None,
                    "recall_after_washout": float(np.mean(scores[anchor + 60:] > theta)) if kind != "clean" else None,
                    "detection_delay_seconds": delay, "theta": theta, "anchor": anchor,
                })
                store[f"{mode}_{window}_ex{ex}_{kind}_scores"] = scores
                store[f"{mode}_{window}_ex{ex}_{kind}_labels"] = labels
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_mode_window.csv", index=False)
    np.savez_compressed(OUT / "scores.npz", **store)
    summary = frame.groupby(["mode", "window"], dropna=False).agg(
        auc_median=("auc", "median"), pr_auc_median=("pr_auc", "median"),
        fpr_max=("fpr_clean_after_anchor", "max"),
        recall_median=("recall_after_washout", "median"),
        delay_median=("detection_delay_seconds", "median"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    verdicts = []
    for _, row in summary.iterrows():
        verdicts.append({
            "mode": row["mode"], "window": row["window"],
            "auc_median": row["auc_median"], "fpr_max": row["fpr_max"],
            "passed": bool(row["auc_median"] >= 0.80 and row["fpr_max"] <= 0.05),
        })
    (OUT / "verdict.json").write_text(json.dumps({
        "criteria": {"auc_median_min": 0.80, "clean_fpr_max": 0.05},
        "by_mode_window": verdicts,
        "next_action": "fdi_formal_stratified_evaluation",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdicts, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
