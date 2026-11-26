# -*- coding: utf-8 -*-
"""RCSD 受控关系异常注入（CPU，Ridge contemporaneous 条件响应 + 本地正常校准）。
复用 UCI-MGT 注入类型与指标口径；模型为 Ridge（其他通道预测目标），注入作用于目标通道。
仅受控合成异常，非真实故障；阈值取自验证集正常残差。
"""
from pathlib import Path
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = Path(os.getenv("RCSD_OUT", "/root/autodl-tmp/logs_results/RCSD_injection"))
RCSD = Path(os.getenv("RCSD_XLSX", "/root/autodl-tmp/data/RCSD-1YD/Centrifugal compressor _2022.xlsx"))
TARGETS = ["75TI827.pv", "75SI865R.pv"]
KINDS = ["clean", "gain_up", "gain_down", "delay_plus", "no_response", "bias", "drift", "stuck"]


def inject(arr, kind, t0, seed=42):
    a = arr.copy(); orig = arr.copy(); n = len(a)
    rng = np.random.default_rng(seed)
    s0 = max(orig[:t0].std(), 1e-6)
    if kind == "clean": pass
    elif kind == "gain_up": a[t0:] *= 1.05
    elif kind == "gain_down": a[t0:] *= 0.95
    elif kind == "delay_plus": a[t0:] = orig[np.maximum(np.arange(t0, n) - 30, 0)]
    elif kind == "no_response": a[t0:] = orig[t0 - 1] + rng.normal(0, s0 * 0.01, n - t0)
    elif kind == "bias": a[t0:] += 2 * s0
    elif kind == "drift": a[t0:] += 3 * s0 * np.linspace(0, 1, n - t0)
    elif kind == "stuck": a[t0:] = orig[t0 - 1]
    else: raise ValueError(kind)
    return a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(RCSD)
    numeric = [c for c in df.columns if c != "Timestamp"]
    n = len(df)
    train = df.iloc[:int(0.70 * n)]; val = df.iloc[int(0.70 * n):int(0.85 * n)]; test = df.iloc[int(0.85 * n):]
    records = []; store = {}; cals = []
    for target in TARGETS:
        features = [c for c in numeric if c != target]
        scaler = StandardScaler().fit(train[features].to_numpy(float))
        model = Ridge(alpha=1.0).fit(scaler.transform(train[features].to_numpy(float)), train[target].to_numpy(float))
        # 验证集正常残差 -> 本地校准
        val_pred = model.predict(scaler.transform(val[features].to_numpy(float)))
        val_res = np.abs(val[target].to_numpy(float) - val_pred)
        sigma = max(1.4826 * np.median(val_res), 1e-6)
        theta = float(np.quantile(val_res / sigma, 0.99))
        cals.append({"target": target, "sigma": sigma, "theta": theta})
        # 测试集
        Xte = scaler.transform(test[features].to_numpy(float))
        pred = model.predict(Xte)
        actual = test[target].to_numpy(float)
        m = len(test); anchor = int(0.6 * m); wash = anchor + 60
        clean_scores = np.abs(actual - pred) / sigma
        for kind in KINDS:
            inj = inject(actual, kind, anchor)
            scores = np.abs(inj - pred) / sigma
            labels = np.zeros(m, dtype=int) if kind == "clean" else (np.arange(m) >= anchor).astype(int)
            if kind != "clean":
                es = np.concatenate([scores, clean_scores]); el = np.concatenate([labels, np.zeros(m, dtype=int)])
            else:
                es = scores; el = labels
            mask = np.ones(len(es), dtype=bool); mask[:wash] = False
            auc = roc_auc_score(el[mask], es[mask]) if len(np.unique(el[mask])) == 2 else None
            pr = average_precision_score(el[mask], es[mask]) if len(np.unique(el[mask])) == 2 else None
            above = scores > theta; above[:anchor] = False
            consec = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            det = np.where(consec)[0]
            delay = int(det[0] - anchor) if len(det) else None
            records.append({
                "target": target, "kind": kind, "auc": auc, "pr_auc": pr,
                "fpr_clean": float(np.mean(clean_scores[wash:] > theta)) if kind == "clean" else None,
                "recall": float(np.mean(scores[wash:] > theta)) if kind != "clean" else None,
                "delay": delay, "theta": theta, "anchor": anchor,
            })
            store[f"{target}_{kind}_scores"] = scores
    (OUT / "calibration.json").write_text(json.dumps(cals, ensure_ascii=False, indent=2), encoding="utf-8")
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "metrics_by_target.csv", index=False)
    np.savez_compressed(OUT / "scores.npz", **store)
    summary = frame.groupby("kind").agg(auc_mean=("auc", "mean"), pr_auc_mean=("pr_auc", "mean"),
                                        recall_mean=("recall", "mean"), fpr_clean=("fpr_clean", "mean"),
                                        delay_median=("delay", "median")).reset_index()
    summary.to_csv(OUT / "metrics_summary.csv", index=False)
    anomaly = frame[frame.kind != "clean"]; clean = frame[frame.kind == "clean"]
    verdict = {
        "median_anomaly_auc": float(anomaly.auc.median()),
        "median_anomaly_pr_auc": float(anomaly.pr_auc.median()),
        "clean_fpr_max": float(clean.fpr_clean.max()),
        "caveat": "Ridge contemporaneous conditional response; per-target normal validation calibration; controlled synthetic anomalies only, not real faults.",
    }
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
