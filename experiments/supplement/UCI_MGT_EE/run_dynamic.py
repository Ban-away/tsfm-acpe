from pathlib import Path
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

DATA = Path(os.getenv("MGT_DATA", "/root/autodl-tmp/data/UCI_MGT_EE"))
OUT = Path(os.getenv("MGT_OUT", "/root/autodl-tmp/logs_results/UCI_MGT_EE"))
TRAIN_IDS = [1, 9, 20, 21, 23, 24]
TEST_IDS = [4, 22]
RECTANGULAR = {1, 20, 21, 4}
LAGS = [5, 15, 30, 60]
STATE_DELAYS = [0, 5, 15, 30, 60]
RANDOM_SEED = 42


def load_data():
    frames = []
    checks = []
    for split, ids in [("train", TRAIN_IDS), ("test", TEST_IDS)]:
        for ex in ids:
            path = DATA / split / f"ex_{ex}.csv"
            df = pd.read_csv(path)
            required = ["time", "input_voltage", "el_power"]
            assert list(df.columns) == required, (path, df.columns.tolist())
            assert not df.isna().any().any(), f"NaN in {path}"
            assert df.time.is_monotonic_increasing, f"Non-monotonic time in {path}"
            assert not df.time.duplicated().any(), f"Duplicate timestamps in {path}"
            df["experiment"] = ex
            df["sequence_type"] = "rectangular" if ex in RECTANGULAR else "continuous"
            df["split"] = split
            frames.append(df)
            checks.append({
                "file": str(path), "rows": len(df),
                "time_start": float(df.time.iloc[0]), "time_end": float(df.time.iloc[-1]),
                "sequence_type": df.sequence_type.iloc[0],
                "voltage_min": float(df.input_voltage.min()), "voltage_max": float(df.input_voltage.max()),
                "power_min": float(df.el_power.min()), "power_max": float(df.el_power.max()),
            })
    return pd.concat(frames, ignore_index=True), checks


def transition_labels(df):
    dv = df.input_voltage.diff().abs().fillna(0.0).to_numpy()
    med = float(np.median(dv))
    mad = float(np.median(np.abs(dv - med)))
    threshold = max(0.01, 6.0 * mad)
    jumps = (dv > threshold).astype(int)
    width = 15
    transition = np.convolve(jumps, np.ones(2 * width + 1, dtype=int), mode="same") > 0
    return transition, {"jump_threshold_v": threshold, "half_width_seconds": width}


def lag_values(max_lag):
    candidates = [1, 2, 3, 5, 10, 15, 30, 60, 120]
    return [x for x in candidates if x <= max_lag]


def make_xy(df, lag, use_voltage, shuffled=False):
    voltage = df.input_voltage.to_numpy(copy=True)
    if shuffled:
        rng = np.random.default_rng(RANDOM_SEED)
        voltage = rng.permutation(voltage)
    power = df.el_power.to_numpy()
    time = df.time.to_numpy()
    rows, targets = [], []
    for i in range(lag, len(df)):
        features = []
        for p in lag_values(lag):
            features.append(power[i - p])
            if use_voltage:
                features.append(voltage[i - p])
        if use_voltage:
            for w in [5, 15, 60]:
                if w <= lag:
                    features.extend([power[i - w:i].mean(), voltage[i - w:i].mean()])
        rows.append(features)
        targets.append(power[i])
    return np.asarray(rows), np.asarray(targets), time[lag:], power[lag:], voltage[lag:]


def static_xy(df):
    power = df.el_power.to_numpy()
    voltage = df.input_voltage.to_numpy()
    x = np.column_stack([power[:-1], voltage[1:]])
    return x, power[1:], df.time.to_numpy()[1:], power[1:], voltage[1:]


def state_xy(df, delay):
    power = df.el_power.to_numpy()
    voltage = df.input_voltage.to_numpy()
    start = max(1, delay)
    x = np.column_stack([power[start - 1:-1] if start > 0 else power[:-1], voltage[start - delay:len(df) - delay]])
    return x, power[start:], df.time.to_numpy()[start:], power[start:], voltage[start:]


def fit_predict(model, x_train, y_train, x_test, scale=False):
    if scale:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)
    model.fit(x_train, y_train)
    return model.predict(x_test)


def metrics(y, pred, transition=None):
    err = y - pred
    result = {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - np.sum(err ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)),
    }
    if transition is not None:
        steady = ~transition
        result["steady_rmse"] = float(np.sqrt(np.mean(err[steady] ** 2))) if steady.any() else None
        result["transition_rmse"] = float(np.sqrt(np.mean(err[transition] ** 2))) if transition.any() else None
        if steady.any() and transition.any():
            result["transition_over_steady"] = result["transition_rmse"] / max(result["steady_rmse"], 1e-9)
        else:
            result["transition_over_steady"] = None
    return result


def select_models(data):
    selections = {}
    for family in ["arx", "narx", "state"]:
        candidates = LAGS if family != "state" else STATE_DELAYS
        records = []
        for lag in candidates:
            per_experiment = []
            for holdout in TRAIN_IDS:
                train = data[(data.split == "train") & (data.experiment != holdout)]
                valid = data[(data.split == "train") & (data.experiment == holdout)]
                if family == "state":
                    xt, yt, _, _, _ = state_xy(train, lag)
                    xv, yv, _, _, _ = state_xy(valid, lag)
                    pred = fit_predict(Ridge(alpha=1.0), xt, yt, xv, scale=True)
                else:
                    xt, yt, _, _, _ = make_xy(train, lag, True)
                    xv, yv, _, _, _ = make_xy(valid, lag, True)
                    if family == "arx":
                        pred = fit_predict(Ridge(alpha=1.0), xt, yt, xv, scale=True)
                    else:
                        pred = fit_predict(
                            HistGradientBoostingRegressor(
                                max_iter=180, max_depth=6, learning_rate=0.05,
                                l2_regularization=0.01, early_stopping=False,
                                random_state=RANDOM_SEED,
                            ), xt, yt, xv)
                per_experiment.append(metrics(yv, pred)["rmse"])
            records.append({"lag": lag, "cv_macro_rmse": float(np.mean(per_experiment)), "per_experiment_rmse": per_experiment})
        selections[family] = {
            "best": min(records, key=lambda x: x["cv_macro_rmse"]),
            "candidates": records,
        }
    return selections


def final_model(family, lag, train, test, shuffled=False):
    if family == "state":
        xt, yt, _, _, _ = state_xy(train, lag)
        xv, yv, tv, pv, vv = state_xy(test, lag)
        pred = fit_predict(Ridge(alpha=1.0), xt, yt, xv, scale=True)
    elif family == "static":
        xt, yt, _, _, _ = static_xy(train)
        xv, yv, tv, pv, vv = static_xy(test)
        pred = fit_predict(Ridge(alpha=1.0), xt, yt, xv, scale=True)
    else:
        xt, yt, _, _, _ = make_xy(train, lag, family != "ar_only", shuffled)
        xv, yv, tv, pv, vv = make_xy(test, lag, family != "ar_only", shuffled)
        if family in ["arx", "ar_only"]:
            pred = fit_predict(Ridge(alpha=1.0), xt, yt, xv, scale=True)
        else:
            pred = fit_predict(
                HistGradientBoostingRegressor(
                    max_iter=180, max_depth=6, learning_rate=0.05,
                    l2_regularization=0.01, early_stopping=False,
                    random_state=RANDOM_SEED,
                ), xt, yt, xv)
    return yv, pred, tv, pv, vv


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, checks = load_data()
    (OUT / "data_checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    selections = select_models(data)
    (OUT / "model_selection.json").write_text(json.dumps(selections, ensure_ascii=False, indent=2), encoding="utf-8")

    configs = [
        ("persistence", None),
        ("ar_only", selections["arx"]["best"]["lag"]),
        ("static", None),
        ("arx", selections["arx"]["best"]["lag"]),
        ("narx", selections["narx"]["best"]["lag"]),
        ("state", selections["state"]["best"]["lag"]),
        ("shuffled_arx", selections["arx"]["best"]["lag"]),
    ]
    all_metrics = []
    prediction_store = {}
    for model, lag in configs:
        for ex in TRAIN_IDS + TEST_IDS:
            test = data[data.experiment == ex]
            if model == "persistence":
                y = test.el_power.to_numpy()[1:]
                pred = test.el_power.to_numpy()[:-1]
                tv = test.time.to_numpy()[1:]
                pv = y.copy()
                vv = test.input_voltage.to_numpy()[1:]
            else:
                y, pred, tv, pv, vv = final_model(model, lag, data[data.experiment != ex], test, model == "shuffled_arx")
            transition, stage_cfg = transition_labels(test)
            transition = transition[-len(y):]
            row = metrics(y, pred, transition)
            row.update({
                "model": model, "experiment": ex,
                "split": "train" if ex in TRAIN_IDS else "test",
                "sequence_type": test.sequence_type.iloc[0],
                "n": len(y), "lag": lag,
                "transition_threshold_v": stage_cfg["jump_threshold_v"],
            })
            all_metrics.append(row)
            if ex in TEST_IDS:
                prediction_store[f"{model}_ex{ex}_y"] = y
                prediction_store[f"{model}_ex{ex}_pred"] = pred
                prediction_store[f"{model}_ex{ex}_time"] = tv
                prediction_store[f"{model}_ex{ex}_power"] = pv
                prediction_store[f"{model}_ex{ex}_voltage"] = vv
                prediction_store[f"{model}_ex{ex}_transition"] = transition.astype(np.int8)

    frame = pd.DataFrame(all_metrics)
    frame.to_csv(OUT / "metrics_by_experiment.csv", index=False)
    np.savez_compressed(OUT / "predictions.npz", **prediction_store)

    summaries = []
    for model, _ in configs:
        subset = frame[(frame.model == model) & (frame.split == "test")]
        item = {"model": model}
        for col in ["rmse", "mae", "r2", "steady_rmse", "transition_rmse", "transition_over_steady"]:
            item[col + "_mean"] = float(subset[col].mean())
            item[col + "_std"] = float(subset[col].std(ddof=0))
        summaries.append(item)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(OUT / "metrics_summary.csv", index=False)

    arx_row = next(x for x in summaries if x["model"] == "arx")
    ar_only_row = next(x for x in summaries if x["model"] == "ar_only")
    shuffled_row = next(x for x in summaries if x["model"] == "shuffled_arx")
    improvement_no_v = 1 - arx_row["rmse_mean"] / ar_only_row["rmse_mean"]
    improvement_shuffle = 1 - arx_row["rmse_mean"] / shuffled_row["rmse_mean"]
    supported = improvement_no_v > 0.05 and improvement_shuffle > 0.05
    verdict = {
        "dynamic_response_supported": bool(supported),
        "arx_rmse_improvement_over_no_voltage": improvement_no_v,
        "arx_rmse_improvement_over_shuffled_voltage": improvement_shuffle,
        "threshold": 0.05,
        "next_action": "run_controlled_relation_anomaly_injection" if supported else "revise_dynamic_features_and_model_before_injection",
        "chronos2_action": "evaluate_zero_shot_conditional_forecast" if supported else "defer_chronos2_until_simple_dynamic_model_is_fixed",
        "best_lags": {k: v["best"] for k, v in selections.items()},
        "note": "Support means independent predictive value of voltage only. It is not causal proof and not fault-detection evidence.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# UCI-MGT 正常动态可识别性结果",
        "",
        f"- 数据：{len(data)}行；训练{len(TRAIN_IDS)}条，盲测{len(TEST_IDS)}条。",
        f"- 最优lag：{verdict['best_lags']}",
        f"- ARX相对无电压RMSE改善：**{improvement_no_v:.2%}**。",
        f"- ARX相对打乱电压RMSE改善：**{improvement_shuffle:.2%}**。",
        f"- 裁决：**{verdict['dynamic_response_supported']}**（阈值5%）。",
        f"- 下一步：`{verdict['next_action']}`；Chronos-2：`{verdict['chronos2_action']}`。",
        "",
        summary_df.to_string(index=False),
        "",
        "> 该结果只证明控制输入具有独立预测价值，不证明直接因果，也不是故障检测结果。",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
