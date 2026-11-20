from pathlib import Path
import json
import pandas as pd

OUT = Path("/root/autodl-tmp/logs_results/UCI_MGT_EE_chronos2")
frame = pd.read_csv(OUT / "metrics_by_experiment.csv")
summary = frame.groupby("mode").agg(
    rmse_mean=("rmse", "mean"), mae_mean=("mae", "mean"),
    r2_mean=("r2", "mean"), coverage_90=("coverage_90", "mean"),
    coverage_95=("coverage_95", "mean"), interval_width_95=("interval_width_95", "mean"),
).reset_index()
summary.to_csv(OUT / "metrics_summary.csv", index=False)
conditional = frame[frame["mode"] == "conditional"].rmse.mean()
target_only = frame[frame["mode"] == "target_only"].rmse.mean()
shuffled = frame[frame["mode"] == "shuffled"].rmse.mean()
verdict = {
    "conditional_rmse": conditional,
    "target_only_rmse": target_only,
    "shuffled_rmse": shuffled,
    "improvement_over_target_only": 1 - conditional / target_only,
    "improvement_over_shuffled": 1 - conditional / shuffled,
    "zero_shot_supported": False,
    "next_action": "use_arx_for_controlled_relation_anomaly_injection_no_chronos2_finetuning",
    "note": "Conditional covariates are used but do not improve over target-only history. This is not causal evidence or fault-detection evidence.",
}
(OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(verdict, ensure_ascii=False, indent=2))
print(summary.to_string(index=False))
