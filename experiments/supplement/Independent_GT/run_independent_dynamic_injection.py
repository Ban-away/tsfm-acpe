from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"D:\Development\paper\data\main\Independent_GasTurbine_5.68MW_2017H2")
OUT = Path(r"D:\weixw\Documents\deepseek-harness\default-workspace\independent_dynamic")
DRIVERS = ["Compressor inlet air temp. (T1)", "Gas fuel flow", "Gas fuel pressure 1", "Frequency"]
TARGETS = ["Real power", "Turbine temperature T5 #1", "Turbine Exhaust temperature T7 (Average)"]
LAGS = [1, 2, 6, 12, 24, 48]
KINDS = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]


def make_xy(df, target, dynamic):
    max_lag = max(LAGS) if dynamic else 0
    rows, labels = [], []
    for t in range(max_lag, len(df)):
        x = df[DRIVERS].iloc[t].to_numpy(dtype=float)
        if dynamic:
            x = np.r_[x, [df[target].iloc[t - lag] for lag in LAGS]]
        rows.append(x)
        labels.append(df[target].iloc[t])
    return np.asarray(rows), np.asarray(labels)


def fit_model(train, target, dynamic):
    x, y = make_xy(train, target, dynamic)
    scaler = StandardScaler()
    model = Ridge(alpha=1.0).fit(scaler.fit_transform(x), y)
    return scaler, model


def predict_free(df, target, scaler, model, dynamic, anchor, shuffle=False):
    drivers = df[DRIVERS].to_numpy(dtype=float)
    if shuffle:
        drivers = np.random.default_rng(42).permutation(drivers)
    observed = df[target].to_numpy(dtype=float)
    forecast = observed.copy()
    for t in range(anchor, len(df)):
        x = drivers[t]
        if dynamic:
            x = np.r_[x, [forecast[t - lag] for lag in LAGS]]
        forecast[t] = model.predict(scaler.transform(x.reshape(1, -1)))[0]
    return forecast


def inject(df, target, kind, anchor, train):
    out = df.copy()
    if kind == "clean":
        return out
    scale = max(float(train[target].std()), 1e-6)
    before = float(df[target].iloc[:anchor].mean())
    if kind == "gain_up":
        out.loc[anchor:, target] = df[target].iloc[anchor:] + 0.2 * (df[target].iloc[anchor:] - before)
    elif kind == "gain_down":
        out.loc[anchor:, target] = df[target].iloc[anchor:] - 0.2 * (df[target].iloc[anchor:] - before)
    elif kind == "delay_plus":
        for col in DRIVERS:
            out.loc[anchor:, col] = df[col].shift(3).iloc[anchor:].bfill()
    elif kind == "no_response":
        out.loc[anchor:, target] = df[target].iloc[anchor - 1]
    elif kind == "bias":
        out.loc[anchor:, target] = df[target].iloc[anchor:] + 1.5 * scale
    elif kind == "drift":
        out.loc[anchor:, target] = df[target].iloc[anchor:] + scale * np.linspace(0, 1, len(df) - anchor)
    elif kind == "stuck":
        out.loc[anchor:, target] = df[target].iloc[anchor - 1]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_excel(ROOT / "Revised_Data_Turbine.xlsx", sheet_name="Filtered")
    data = data[(data["Gas fuel flow"] > 0) & (data["Real power"] > 0)].reset_index(drop=True)
    n = len(data)
    train = data.iloc[:int(0.70 * n)].reset_index(drop=True)
    val = data.iloc[int(0.70 * n):int(0.85 * n)].reset_index(drop=True)
    test = data.iloc[int(0.85 * n):].reset_index(drop=True)
    records = []
    for target in TARGETS:
        for dynamic in [True, False]:
            scaler, model = fit_model(train, target, dynamic)
            for split_name, split in [("val", val), ("test", test)]:
                for kind in KINDS if split_name == "test" and dynamic else ["clean"]:
                    anchor = max(max(LAGS) if dynamic else 0, int(0.6 * len(split)))
                    injected = inject(split, target, kind, anchor, train)
                    forecast = predict_free(injected, target, scaler, model, dynamic, anchor, shuffle=False)
                    observed = injected[target].to_numpy()
                    scores = np.abs(observed - forecast)
                    clean_forecast = predict_free(split, target, scaler, model, dynamic, anchor)
                    clean_scores = np.abs(split[target].to_numpy() - clean_forecast)
                    sigma = max(1.4826 * np.median(clean_scores[anchor:]), 1e-6)
                    theta = float(np.quantile(clean_scores[anchor:] / sigma, 0.99))
                    if kind == "clean":
                        labels = np.zeros(len(scores), dtype=int)
                    else:
                        labels = (np.arange(len(scores)) >= anchor).astype(int)
                    eval_scores = np.r_[scores, clean_scores]
                    eval_labels = np.r_[labels, np.zeros(len(clean_scores), dtype=int)]
                    mask = np.ones(len(eval_scores), dtype=bool)
                    mask[:anchor + 24] = False
                    auc = roc_auc_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
                    pr = average_precision_score(eval_labels[mask], eval_scores[mask]) if len(np.unique(eval_labels[mask])) == 2 else None
                    records.append({
                        "target": target, "model": "dynamic" if dynamic else "no_driver", "split": split_name,
                        "kind": kind, "auc": auc, "pr_auc": pr,
                        "fpr": float(np.mean(clean_scores[anchor + 24:] / sigma > theta)) if kind == "clean" else None,
                        "recall": float(np.mean(scores[anchor + 24:] / sigma > theta)) if kind != "clean" else None,
                        "theta": theta,
                    })
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_target_model_kind.csv", index=False)
    summary = frame[frame.model == "dynamic"].groupby("target").agg(
        auc_median=("auc", "median"), pr_auc_median=("pr_auc", "median"),
        fpr_max=("fpr", "max"), recall_median=("recall", "median"),
    ).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    print(json.dumps({
        "rows_used": n,
        "summary": summary.to_dict(orient="records"),
        "note": "Synthetic injections on real normal data; no fault labels and no absolute dates.",
    }, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
