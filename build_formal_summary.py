from pathlib import Path
import json
import pandas as pd

ROOT = Path("/root/autodl-tmp/logs_results")
OUT = ROOT / "Formal_Summary"
OUT.mkdir(exist_ok=True)

calibration = pd.read_csv(ROOT / "UCI_MGT_EE_formal_calibration" / "metrics_summary.csv")
fdi03 = json.loads((ROOT / "DS03_formal_stats" / "formal_metrics.json").read_text())
fdi04 = json.loads((ROOT / "DS04_formal_stats" / "formal_metrics.json").read_text())
aero0 = json.loads((ROOT / "Aero_E3_reproduce" / "aero_f0b_E3_residual.json").read_text())
aero2 = json.loads((ROOT / "Aero_E3_reproduce_noise2" / "aero_f0b_E3_residual.json").read_text())
gt = json.loads((ROOT / "GT_formal" / "verdict.json").read_text())

summary = {
    "uci_mgt": calibration.to_dict(orient="records"),
    "fdi_ds03": fdi03,
    "fdi_ds04": fdi04,
    "aero_noise0": aero0,
    "aero_noise2": aero2,
    "gt_dynamic": gt,
}
(OUT / "formal_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

lines = [
    "# 核心正式实验结果汇总",
    "",
    "## UCI-MGT 校准",
    "",
    calibration.to_string(index=False),
    "",
    "## FDI DS03",
    "",
    f"- AUC={fdi03['overall']['auc']:.4f}；Top-1={fdi03['overall']['top1']:.4f}；Top-3={fdi03['overall']['top3']:.4f}。",
    f"- Bootstrap 95% CI见`DS03_formal_stats/bootstrap_ci.csv`。P95工作点见`workpoints.csv`。",
    "",
    "## FDI DS04",
    "",
    f"- AUC={fdi04['overall']['auc']:.4f}；Top-1={fdi04['overall']['top1']:.4f}；Top-3={fdi04['overall']['top3']:.4f}；Top-3覆盖率={fdi04['overall']['top3_coverage']:.4f}。",
    "",
    "## Aero",
    "",
    f"- Noise0：Window AUC={aero0['window_level']['auc']}，Flight AUC={aero0['flight_level']['auc']}。",
    f"- Noise2：Window AUC={aero2['window_level']['auc']}，Flight AUC={aero2['flight_level']['auc']}，窗口FPR={aero2['window_level']['fpr']:.4f}。",
    "",
    "## GT-SysID",
    "",
    "分历史长度和目标的结果见`GT_formal/by_history_target.csv`。",
    "",
    "## 禁止的过度结论",
    "",
    "- 归纳校准不能替代部署校准；direct truth不等于现场可用健康真值；动态增益不等于直接因果；Noise2窗口FPR不能省略；完整周期和振动融合仍未验证。",
]
(OUT / "formal_summary.md").write_text("\n".join(lines), encoding="utf-8")
print(OUT / "formal_summary.md")
