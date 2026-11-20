from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(os.getenv("FDI_ROOT", "/root/autodl-tmp/data/FDI-Bench/DS03"))
OUT = Path(os.getenv("FDI_OUT", "/root/autodl-tmp/logs_results/FDI_DS03_direct_truth"))
OUT.mkdir(parents=True, exist_ok=True)
metadata = json.loads((ROOT / "metadata" / "suite_metadata.json").read_text())
sensors = metadata["selected_sensors"].split(",")
family = pd.read_csv(ROOT / "metadata" / "family_manifest.csv")
if "affected_sensor" in family.columns:
    fault_to_sensor = dict(zip(family.fault_id, family.affected_sensor))
else:
    def affected_names(row):
        values = []
        for column in ["drift_measurements", "step_measurements"]:
            value = row.get(column)
            if pd.notna(value) and str(value).strip():
                values.append(str(value))
        return ",".join(values)
    fault_to_sensor = dict(zip(family.fault_id, family.apply(affected_names, axis=1)))
val = pd.read_parquet(ROOT / "parquet" / "val.parquet")
test = pd.read_parquet(ROOT / "parquet" / "test.parquet")
for frame in [val, test]:
    frame.drop(frame[frame.flight_cycle <= 5].index, inplace=True)
    frame.reset_index(drop=True, inplace=True)
fault_columns = [c for c in ["fault_on", "fault_a_on", "fault_b_on", "fault_c_on"] if c in test.columns]
val_labels = val[fault_columns].max(axis=1).to_numpy().astype(int)
val_normal = val[val_labels == 0]
test["affected_sensor"] = test.fault_id.map(fault_to_sensor)
labels = test[fault_columns].max(axis=1).to_numpy().astype(int)
raw = np.column_stack([np.abs(test[f"{s}_obs"] - test[f"{s}_truth"]) for s in sensors])
raw_val = np.column_stack([np.abs(val_normal[f"{s}_obs"] - val_normal[f"{s}_truth"]) for s in sensors])
test_scores = raw.copy()
val_scores = raw_val.copy()
for engine, idx in test.groupby("engine_id").indices.items():
    idx = np.asarray(idx)
    normal_idx = idx[labels[idx] == 0]
    for j in range(len(sensors)):
        center = np.median(raw[normal_idx, j])
        scale = max(1.4826 * np.median(np.abs(raw[normal_idx, j] - center)), 1e-6)
        test_scores[idx, j] = np.abs(raw[idx, j] - center) / scale
for engine, idx in val_normal.groupby("engine_id").indices.items():
    idx = np.asarray(idx)
    for j in range(len(sensors)):
        center = np.median(raw_val[idx, j])
        scale = max(1.4826 * np.median(np.abs(raw_val[idx, j] - center)), 1e-6)
        val_scores[idx, j] = np.abs(raw_val[idx, j] - center) / scale
alarm = test_scores.max(axis=1)
theta = float(np.quantile(val_scores.max(axis=1), 0.99))
affected = test.affected_sensor.to_numpy()
top1, top3, top3_coverage = [], [], []
for i in np.where(labels == 1)[0]:
    ranking = np.argsort(-test_scores[i])
    affected_set = str(affected[i]).split(",")
    top1.append(any(a == sensors[ranking[0]] for a in affected_set))
    top3_names = [sensors[j] for j in ranking[:3]]
    top3.append(any(a in top3_names for a in affected_set))
    top3_coverage.append(len(set(affected_set).intersection(top3_names)) / len(affected_set))
result = {
    "auc": roc_auc_score(labels, alarm),
    "pr_auc": average_precision_score(labels, alarm),
    "fpr_normal": float(np.mean(alarm[labels == 0] > theta)),
    "recall_fault": float(np.mean(alarm[labels == 1] > theta)),
    "affected_top1": float(np.mean(top1)),
    "affected_top3": float(np.mean(top3)),
    "affected_top3_coverage": float(np.mean(top3_coverage)),
    "theta": theta,
}
(OUT / "verdict.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
np.savez_compressed(OUT / "scores.npz", scores=test_scores, labels=labels, affected=affected)
print(json.dumps(result, ensure_ascii=False, indent=2))
