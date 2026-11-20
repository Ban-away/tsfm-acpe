from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_dynamic import load_data, final_model, make_xy

OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE_injection"))
LAG = 60
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]


def apply_injection(df, kind, t0, seed=42):
    power = df.el_power.to_numpy(copy=True)
    original = power.copy()
    n = len(power)
    rng = np.random.default_rng(seed)
    if kind == "clean":
        pass
    elif kind == "gain_up":
        power[t0:] *= 1.05
    elif kind == "gain_down":
        power[t0:] *= 0.95
    elif kind == "delay_plus":
        power[t0:] = original[np.maximum(np.arange(t0, n) - 30, 0)]
    elif kind == "no_response":
        noise = rng.normal(0, max(original[:t0].std() * 0.01, 1e-6), n - t0)
        power[t0:] = original[t0 - 1] + noise
    elif kind == "bias":
        power[t0:] += 2 * original[:t0].std()
    elif kind == "drift":
        power[t0:] += 3 * original[:t0].std() * np.linspace(0, 1, n - t0)
    elif kind == "stuck":
        power[t0:] = original[t0 - 1]
    else:
        raise ValueError(kind)
    result = df.copy()
    result["el_power"] = power
    return result


def score_run(train, test, kind, t0):
    injected = apply_injection(test, kind, t0)
    y, pred, tv, pv, vv = final_model("arx", LAG, train, injected)
    return y, pred, tv, pv, vv


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = load_data()
    train = data[data.split == "train"]

    validation_scores = {"rectangular": [], "continuous": []}
    for holdout in TRAIN_IDS:
        valid = data[(data.split == "train") & (data.experiment == holdout)]
        y, pred, _, _, _ = final_model("arx", LAG, data[(data.split == "train") & (data.experiment != holdout)], valid)
        sequence_type = valid.sequence_type.iloc[0]
        validation_scores[sequence_type].extend(np.abs(y - pred).tolist())
    sigma = {k: max(1.4826 * np.median(v), 1e-6) for k, v in validation_scores.items()}
    theta = {k: float(np.quantile(validation_scores[k] / sigma[k], 0.99)) for k in sigma}
    (OUT / "calibration.json").write_text(json.dumps({"sigma": sigma, "theta_p99": theta}, indent=2), encoding="utf-8")

    kinds = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]
    records = []
    store = {}
    for ex in TEST_IDS:
        test = data[data.experiment == ex]
        sequence_type = test.sequence_type.iloc[0]
        t0 = max(LAG, int(0.6 * len(test)))
        for kind in kinds:
            y, pred, tv, pv, vv = score_run(train, test, kind, t0)
            scores = np.abs(y - pred) / sigma[sequence_type]
            labels = np.zeros(len(y), dtype=int) if kind == "clean" else (np.arange(len(y)) >= t0).astype(int)
            score_parts = [scores]
            label_parts = [labels]
            if kind != "clean":
                clean_y, clean_pred, _, _, _ = score_run(train, test, "clean", t0)
                clean_scores = np.abs(clean_y - clean_pred) / sigma[sequence_type]
                score_parts.append(clean_scores)
                label_parts.append(np.zeros(len(y), dtype=int))
            eval_scores = np.concatenate(score_parts)
            eval_labels = np.concatenate(label_parts)
            mask = np.ones(len(eval_scores), dtype=bool)
            mask[:t0 + 60] = False
            auc = roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            pr = average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
            above = scores > theta[sequence_type]
            consecutive = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            detect_indices = np.where(consecutive)[0]
            detection_delay = int(detect_indices[0] - t0) if len(detect_indices) else None
            records.append({
                "experiment": ex, "kind": kind, "sequence_type": sequence_type,
                "auc": auc, "pr_auc": pr,
                "fpr_clean_after_t0": float(np.mean(scores[t0 + 60:] > theta[sequence_type])) if kind == "clean" else None,
                "recall_after_washout": float(np.mean(scores[t0 + 60:] > theta[sequence_type])) if kind != "clean" else None,
                "detection_delay_seconds": detection_delay,
                "theta": theta[sequence_type], "t0": t0,
            })
            store[f"ex{ex}_{kind}_scores"] = scores
            store[f"ex{ex}_{kind}_labels"] = labels
            store[f"ex{ex}_{kind}_y"] = y
            store[f"ex{ex}_{kind}_pred"] = pred
            store[f"ex{ex}_{kind}_time"] = tv
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_experiment.csv", index=False)
    np.savez_compressed(OUT / "scores.npz", **store)
    summary = frame.groupby("kind").agg(
        auc_mean=("auc", "mean"), pr_auc_mean=("pr_auc", "mean"),
        recall_mean=("recall_after_washout", "mean"),
        fpr_clean=("fpr_clean_after_t0", "mean"),
        delay_median=("detection_delay_seconds", "median"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    anomaly = frame[frame.kind != "clean"]
    clean = frame[frame.kind == "clean"]
    verdict = {
        "median_anomaly_auc": float(anomaly.auc.median()),
        "median_anomaly_pr_auc": float(anomaly.pr_auc.median()),
        "clean_fpr_max": float(clean.fpr_clean_after_t0.max()),
        "next_action": "extend_to_aero_and_fdi" if anomaly.auc.median() >= 0.80 and clean.fpr_clean_after_t0.max() <= 0.05 else "revise_response_model_and_injection_strength",
        "caveat": "Controlled relation anomalies only; not field fault validation.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
