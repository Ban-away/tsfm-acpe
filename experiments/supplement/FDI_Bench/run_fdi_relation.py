from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

ROOT = Path(os.getenv("FDI_ROOT", "/root/autodl-tmp/data/FDI-Bench/DS03"))
OUT = Path(os.getenv("FDI_OUT", "/root/autodl-tmp/logs_results/FDI_DS03_relation_truth_hgb"))
ESTIMATOR = os.getenv("FDI_ESTIMATOR", "hgb")
CALIBRATION = os.getenv("FDI_CALIBRATION", "engine")
CONDITIONS = ["XM", "ALT", "DTISA", "EPR"]
HISTORY = [1, 2, 5]


def load_split(name):
    return pd.read_parquet(ROOT / "parquet" / f"{name}.parquet")


def feature_frame(df, target, sensors, mode):
    conditions = df[CONDITIONS].to_numpy()
    target_col = target + "_obs"
    sensor_cols = [s + "_obs" for s in sensors]
    target_history = []
    other_history = []
    grouped = df.groupby("engine_id", sort=False)
    for lag in HISTORY:
        target_history.append(grouped[target_col].shift(lag).to_numpy())
        if mode in ["dynamic_cross", "shuffled_dynamic", "no_condition"]:
            other_history.append(grouped[sensor_cols].shift(lag).to_numpy())
    target_history = np.column_stack(target_history)
    if mode == "ar_only":
        return np.column_stack([target_history, conditions])
    current_other = df[sensor_cols].to_numpy()
    if mode == "static_cross":
        return np.column_stack([current_other, target_history, conditions])
    other_history = np.concatenate(other_history, axis=1)
    if mode == "shuffled_dynamic":
        rng = np.random.default_rng(42)
        current_other = rng.permutation(current_other)
        other_history = rng.permutation(other_history)
    if mode == "no_condition":
        return np.column_stack([current_other, other_history, target_history])
    return np.column_stack([current_other, other_history, target_history, conditions])


def fit_sensor_model(train, target, sensors, mode):
    x = feature_frame(train, target, sensors, mode)
    y = train[target + "_truth"].to_numpy()
    imputer = SimpleImputer(strategy="median")
    x = imputer.fit_transform(x)
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    if ESTIMATOR == "hgb":
        model = HistGradientBoostingRegressor(
            max_iter=140, max_depth=6, learning_rate=0.05,
            l2_regularization=0.01, early_stopping=False,
            random_state=42,
        )
    else:
        model = Ridge(alpha=1.0, solver="lsqr")
    model.fit(x, y)
    return imputer, scaler, model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    metadata = json.loads((ROOT / "metadata" / "suite_metadata.json").read_text())
    sensors = metadata["selected_sensors"].split(",")
    family = pd.read_csv(ROOT / "metadata" / "family_manifest.csv")
    fault_to_sensor = dict(zip(family.fault_id, family.affected_sensor))

    for frame in [train, val, test]:
        frame.drop(frame[frame.flight_cycle <= max(HISTORY)].index, inplace=True)
        frame.reset_index(drop=True, inplace=True)
    train_normal = train[train.fault_on == 0]
    val_normal = val[val.fault_on == 0]
    test_normal = test[test.fault_on == 0]
    test_fault = test[test.fault_on == 1]
    test["affected_sensor"] = test.fault_id.map(fault_to_sensor)

    model_configs = [
        ("ar_only", ["ar_only"]),
        ("static_cross", ["static_cross"]),
        ("dynamic_cross", ["dynamic_cross"]),
        ("shuffled_dynamic", ["shuffled_dynamic"]),
        ("no_condition", ["no_condition"]),
    ]
    all_results = []
    store = {}
    for model_name, modes in model_configs:
        mode = modes[0]
        test_scores = np.zeros((len(test), len(sensors)))
        val_scores = np.zeros((len(val_normal), len(sensors)))
        for j, target in enumerate(sensors):
            other = [s for s in sensors if s != target]
            imputer, scaler, model = fit_sensor_model(train_normal, target, other, mode)
            x_test = imputer.transform(feature_frame(test, target, other, mode))
            x_val = imputer.transform(feature_frame(val_normal, target, other, mode))
            residual_test = np.abs(test[target + "_obs"].to_numpy() - model.predict(x_test))
            residual_val = np.abs(val_normal[target + "_obs"].to_numpy() - model.predict(x_val))
            test_scores[:, j] = residual_test
            val_scores[:, j] = residual_val
        labels = test.fault_on.to_numpy().astype(int)
        if CALIBRATION == "engine":
            for engine, idx in test.groupby("engine_id").indices.items():
                idx = np.asarray(idx)
                normal_idx = idx[labels[idx] == 0]
                for j in range(len(sensors)):
                    center = np.median(test_scores[normal_idx, j])
                    scale = max(1.4826 * np.median(np.abs(test_scores[normal_idx, j] - center)), 1e-6)
                    test_scores[idx, j] = np.abs(test_scores[idx, j] - center) / scale
            for engine, idx in val_normal.groupby("engine_id").indices.items():
                idx = np.asarray(idx)
                for j in range(len(sensors)):
                    center = np.median(val_scores[idx, j])
                    scale = max(1.4826 * np.median(np.abs(val_scores[idx, j] - center)), 1e-6)
                    val_scores[idx, j] = np.abs(val_scores[idx, j] - center) / scale
        else:
            for j in range(len(sensors)):
                scale = max(1.4826 * np.median(val_scores[:, j]), 1e-6)
                test_scores[:, j] /= scale
                val_scores[:, j] /= scale
        alarm_test = test_scores.max(axis=1)
        alarm_val = val_scores.max(axis=1)
        theta = float(np.quantile(alarm_val, 0.99))
        labels = test.fault_on.to_numpy().astype(int)
        auc = roc_auc_score(labels, alarm_test)
        pr = average_precision_score(labels, alarm_test)
        engine_aucs = []
        for _, idx in test.groupby("engine_id").indices.items():
            idx = np.asarray(idx)
            if len(np.unique(labels[idx])) == 2:
                engine_aucs.append(roc_auc_score(labels[idx], alarm_test[idx]))
        fault_mask = labels == 1
        normal_mask = labels == 0
        affected = test.affected_sensor.to_numpy()
        top1_hits, top3_hits, top3_coverages = [], [], []
        for i in np.where(fault_mask)[0]:
            ranking = np.argsort(-test_scores[i])
            affected_set = str(affected[i]).split(",")
            top1_hits.append(any(a == sensors[ranking[0]] for a in affected_set))
            top3_names = [sensors[j] for j in ranking[:3]]
            top3_hits.append(any(a in top3_names for a in affected_set))
            top3_coverages.append(len(set(affected_set).intersection(top3_names)) / len(affected_set))
        delays = []
        for engine, idx in test.groupby("engine_id").indices.items():
            idx = np.asarray(idx)
            above = alarm_test[idx] > theta
            fault_indices = idx[labels[idx] == 1]
            if len(fault_indices) == 0:
                continue
            onset = fault_indices.min()
            above[:onset] = False
            consecutive = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            detect = np.where(consecutive)[0]
            if len(detect):
                first = detect[0]
                if first >= onset:
                    delays.append(first - onset)
        result = {
            "model": model_name, "auc": auc, "pr_auc": pr,
            "engine_auc_mean": float(np.mean(engine_aucs)),
            "engine_auc_median": float(np.median(engine_aucs)),
            "fpr_normal": float(np.mean(alarm_test[normal_mask] > theta)),
            "recall_fault": float(np.mean(alarm_test[fault_mask] > theta)),
            "affected_top1": float(np.mean(top1_hits)),
            "affected_top3": float(np.mean(top3_hits)),
            "affected_top3_coverage": float(np.mean(top3_coverages)),
            "delay_median": float(np.median(delays)) if delays else None,
            "n_engines_with_delay": len(delays), "theta": theta,
        }
        all_results.append(result)
        store[f"{model_name}_scores"] = test_scores
        store[f"{model_name}_labels"] = labels
        store[f"{model_name}_affected"] = affected
        print(json.dumps(result), flush=True)
    frame = pd.DataFrame(all_results)
    frame.to_csv(OUT / "metrics_by_model.csv", index=False)
    np.savez_compressed(OUT / "scores.npz", **store)
    dynamic = next(x for x in all_results if x["model"] == "dynamic_cross")
    ar_only = next(x for x in all_results if x["model"] == "ar_only")
    static = next(x for x in all_results if x["model"] == "static_cross")
    verdict = {
        "dynamic_auc_gain_over_ar_only": dynamic["auc"] - ar_only["auc"],
        "dynamic_auc_gain_over_static": dynamic["auc"] - static["auc"],
        "dynamic_top1": dynamic["affected_top1"],
        "dynamic_top3": dynamic["affected_top3"],
        "dynamic_fpr": dynamic["fpr_normal"],
        "next_action": "run_ds04_and_aero" if dynamic["auc"] > ar_only["auc"] and dynamic["affected_top1"] >= 0.50 and dynamic["fpr_normal"] <= 0.05 else "review_fdi_feature_roles_and_thresholds",
        "caveat": "Pre-fault observations are inputs; truth is used only as the denoising target during training, never as a deployment input.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
