from pathlib import Path
import json
import pandas as pd

OUT = Path("/root/autodl-tmp/logs_results/UCI_MGT_EE")
frame = pd.read_csv(OUT / "metrics_by_experiment.csv")
pivot = frame.pivot(index="experiment", columns="model", values="rmse")
gains = 1 - pivot["arx"] / pivot["ar_only"]
positive = gains[gains > 0]
summary = pd.read_csv(OUT / "metrics_summary.csv")
arx = summary[summary.model == "arx"].iloc[0]
ar_only = summary[summary.model == "ar_only"].iloc[0]
shuffled = summary[summary.model == "shuffled_arx"].iloc[0]
verdict = {
    "status": "weakly_supported",
    "arx_rmse_improvement_over_no_voltage": float(1 - arx.rmse_mean / ar_only.rmse_mean),
    "arx_rmse_improvement_over_shuffled_voltage": float(1 - arx.rmse_mean / shuffled.rmse_mean),
    "positive_experiments": int((gains > 0).sum()),
    "total_experiments": int(len(gains)),
    "per_experiment_gain": {str(int(k)): float(v) for k, v in gains.items()},
    "interpretation": "Marginal gain over power-only AR is small but directionally consistent in 7/8 experiments. Voltage is clearly informative relative to shuffled voltage.",
    "next_action": "evaluate_chronos2_zero_shot_conditional_forecast_before_relation_anomaly_injection",
    "caveat": "Weak predictive association is not direct causal evidence and not fault-detection evidence.",
}
(OUT / "verdict_v2.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
lines = [
    "# UCI-MGT 基线复核 v2",
    "",
    f"- ARX相对无电压RMSE改善：**{verdict['arx_rmse_improvement_over_no_voltage']:.2%}**。",
    f"- ARX相对打乱电压RMSE改善：**{verdict['arx_rmse_improvement_over_shuffled_voltage']:.2%}**。",
    f"- 方向一致实验：**{verdict['positive_experiments']}/{verdict['total_experiments']}**。",
    "- 调整：不直接进入异常注入，先执行Chronos-2零样本条件预测。",
    "- 结论等级：弱但较一致的独立预测贡献，不宣称直接因果。",
    "",
    summary.to_string(index=False),
]
(OUT / "report_v2.md").write_text("\n".join(lines), encoding="utf-8")
print(json.dumps(verdict, ensure_ascii=False, indent=2))
