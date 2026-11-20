from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SUITE = os.getenv("FDI_SUITE", "DS03")
ROOT = Path(f"/root/autodl-tmp/data/FDI-Bench/{SUITE}")
RESULT = Path(os.getenv("FDI_RESULT", f"/root/autodl-tmp/logs_results/FDI_{SUITE}_direct_truth"))
OUT = Path(os.getenv("FDI_OUT", f"/root/autodl-tmp/logs_results/{SUITE}_formal_stats"))
N_BOOT = int(os.getenv("FDI_BOOT", "300"))
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scores_file = np.load(RESULT / "scores.npz", allow_pickle=True)
    scores = scores_file["scores"]
    labels = scores_file["labels"]
    affected = scores_file["affected"]
    verdict = json.loads((RESULT / "verdict.json").read_text())
    theta = verdict["theta"]
    metadata = json.loads((ROOT / "metadata" / "suite_metadata.json").read_text())
    sensors = metadata["selected_sensors"].split(",")
    test = pd.read_parquet(ROOT / "parquet" / "test.parquet")
    test = test[test.flight_cycle > 5].reset_index(drop=True)
    assert len(test) == len(scores), (len(test), len(scores))
    fault_columns = [c for c in ["fault_on", "fault_a_on", "fault_b_on", "fault_c_on"] if c in test.columns]
    labels = test[fault_columns].max(axis=1).to_numpy().astype(int)
    alarm = scores.max(axis=1)
    affected = test.fault_id.map(dict(zip(pd.read_csv(ROOT / "metadata" / "family_manifest.csv").fault_id, affected))) if False else affected
    family_manifest = pd.read_csv(ROOT / "metadata" / "family_manifest.csv")
    if "affected_sensor" in family_manifest.columns:
        fault_to_sensor = dict(zip(family_manifest.fault_id, family_manifest.affected_sensor))
    else:
        def affected_names(row):
            values = []
            for column in ["drift_measurements", "step_measurements"]:
                value = row.get(column)
                if pd.notna(value) and str(value).strip():
                    values.append(str(value))
            return ",".join(values)
        fault_to_sensor = dict(zip(family_manifest.fault_id, family_manifest.apply(affected_names, axis=1)))
    affected = test.fault_id.map(fault_to_sensor).to_numpy()

    def metrics_at(indices):
        indices = np.asarray(indices)
        y = labels[indices]
        s = alarm[indices]
        result = {}
        if len(np.unique(y)) == 2:
            result["auc"] = roc_auc_score(y, s)
            result["pr_auc"] = average_precision_score(y, s)
        else:
            result["auc"] = np.nan
            result["pr_auc"] = np.nan
        top1, top3, coverage = [], [], []
        for i in indices[y == 1]:
            ranking = np.argsort(-scores[i])
            names = [sensors[j] for j in ranking[:3]]
            aset = str(affected[i]).split(",")
            top1.append(any(a == sensors[ranking[0]] for a in aset))
            top3.append(any(a in names for a in aset))
            coverage.append(len(set(aset).intersection(names)) / len(aset))
        result.update({
            "fpr": float(np.mean(s[y == 0] > theta)) if np.any(y == 0) else np.nan,
            "recall": float(np.mean(s[y == 1] > theta)) if np.any(y == 1) else np.nan,
            "top1": float(np.mean(top1)) if top1 else np.nan,
            "top3": float(np.mean(top3)) if top3 else np.nan,
            "top3_coverage": float(np.mean(coverage)) if coverage else np.nan,
        })
        return result

    overall = metrics_at(np.arange(len(test)))
    rng = np.random.default_rng(SEED)
    engines = test.engine_id.unique()
    boot = []
    for _ in range(N_BOOT):
        sampled = rng.choice(engines, size=len(engines), replace=True)
        indices = np.concatenate([np.where(test.engine_id.to_numpy() == engine)[0] for engine in sampled])
        boot.append(metrics_at(indices))
    ci_rows = []
    for key in ["auc", "pr_auc", "fpr", "recall", "top1", "top3", "top3_coverage"]:
        values = np.array([b[key] for b in boot], dtype=float)
        values = values[np.isfinite(values)]
        ci_rows.append({
            "metric": key,
            "estimate": overall[key],
            "ci_low": float(np.quantile(values, 0.025)),
            "ci_high": float(np.quantile(values, 0.975)),
        })
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(OUT / "bootstrap_ci.csv", index=False)

    by_family = []
    for fault_id, idx in test.groupby("fault_id").indices.items():
        row = metrics_at(np.asarray(idx))
        row["fault_id"] = fault_id
        by_family.append(row)
    family_df = pd.DataFrame(by_family)
    family_df.to_csv(OUT / "by_fault_family.csv", index=False)
    family_macro = family_df[["auc", "pr_auc", "fpr", "recall", "top1", "top3", "top3_coverage"]].mean().to_dict()

    family_type = family_manifest.copy()
    if "fault_type" in family_type.columns:
        type_map = dict(zip(family_type.fault_id, family_type.fault_type))
    elif "family_group" in family_type.columns:
        type_map = dict(zip(family_type.fault_id, family_type.family_group))
    else:
        type_map = {fid: ("drift" if str(fid).startswith("drift") else "step") for fid in family_type.fault_id}
    by_type = []
    for fault_type, idx in test.assign(fault_type=test.fault_id.map(type_map)).groupby("fault_type").indices.items():
        row = metrics_at(np.asarray(idx))
        row["fault_type"] = fault_type
        by_type.append(row)
    type_df = pd.DataFrame(by_type)
    type_df.to_csv(OUT / "by_fault_type.csv", index=False)

    delays = []
    for engine, idx in test.groupby("engine_id").indices.items():
        idx = np.asarray(idx)
        onset = idx[labels[idx] == 1].min()
        above = alarm[idx] > theta
        above[:onset] = False
        consecutive = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
        detect = np.where(consecutive)[0]
        if len(detect):
            delays.append(detect[0] - onset)
    val = pd.read_parquet(ROOT / "parquet" / "val.parquet")
    val = val[val.flight_cycle > 5].reset_index(drop=True)
    val_fault_columns = [c for c in ["fault_on", "fault_a_on", "fault_b_on", "fault_c_on"] if c in val.columns]
    val_normal = val[val[val_fault_columns].max(axis=1) == 0]
    raw_val = np.column_stack([np.abs(val_normal[f"{s}_obs"] - val_normal[f"{s}_truth"]) for s in sensors])
    val_scores = raw_val.copy()
    for engine, idx in val_normal.groupby("engine_id").indices.items():
        idx = np.asarray(idx)
        for j in range(len(sensors)):
            center = np.median(raw_val[idx, j])
            scale = max(1.4826 * np.median(np.abs(raw_val[idx, j] - center)), 1e-6)
            val_scores[idx, j] = np.abs(raw_val[idx, j] - center) / scale
    alarm_val = val_scores.max(axis=1)
    workpoint_rows = []
    for quantile in [0.95, 0.97, 0.99]:
        work_theta = float(np.quantile(alarm_val, quantile))
        work_above = alarm > work_theta
        row = {
            "quantile": quantile, "theta": work_theta,
            "fpr": float(np.mean(work_above[labels == 0])),
            "recall": float(np.mean(work_above[labels == 1])),
        }
        work_delays = []
        for engine, idx in test.groupby("engine_id").indices.items():
            idx = np.asarray(idx)
            onset = idx[labels[idx] == 1].min()
            above = work_above[idx].copy()
            above[:onset] = False
            consecutive = np.convolve(above.astype(int), np.ones(3, dtype=int), mode="full") >= 3
            detect = np.where(consecutive)[0]
            if len(detect):
                work_delays.append(detect[0] - onset)
        row["delay_median"] = float(np.median(work_delays)) if work_delays else None
        row["n_engines_with_delay"] = len(work_delays)
        workpoint_rows.append(row)
    workpoint_df = pd.DataFrame(workpoint_rows)
    workpoint_df.to_csv(OUT / "workpoints.csv", index=False)
    final = {
        "suite": SUITE,
        "overall": overall,
        "family_macro": family_macro,
        "delay_median": float(np.median(delays)) if delays else None,
        "n_engines_with_delay": len(delays),
        "theta": theta,
        "workpoints": workpoint_rows,
        "note": "Bootstrap by engine, 300 replicates. Direct truth is an oracle/reference baseline, not a deployment guarantee.",
    }
    (OUT / "formal_metrics.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2))
    print(ci_df.to_string(index=False))
    print(type_df.to_string(index=False))
    print(workpoint_df.to_string(index=False))


if __name__ == "__main__":
    main()
