# -*- coding: utf-8 -*-
"""评测单入口（手册 §2.4）：所有方法输出统一 scores[n_win] + alarms[n_win]，由本模块出全部指标。

杜绝"各方法各算各的 F1"：基线与本方法走同一入口、同一口径。
产出：per-unit 指标 dict + 门判定 + report.md + metrics.json（写入 run 目录）。
"""
import json
import os
import numpy as np
from . import metrics as M


def gate_check(summary, cfg):
    g = cfg["gates"]
    far_max = g["far_max"] if g["far_max"] is not None else cfg["calib"]["alpha"]
    checks = {}
    roll_late = summary.get("auc_roll_late_mean")
    checks["G1_rolling_auc"] = (roll_late is not None and not np.isnan(roll_late)
                                and roll_late >= g["auc_roll_late_min"])
    cyc = summary.get("auc_cycle_mean")
    checks["G1b_cycle_auc"] = (cyc is not None and not np.isnan(cyc) and cyc >= g["auc_cycle_min"])
    far = summary.get("far_primary")
    checks["G2_far"] = (far is not None and not np.isnan(far) and far <= far_max)
    checks["G3_events"] = summary.get("n_detected", 0) >= g["onset_min_detected"]
    lat = summary.get("ms_per_window")
    checks["G4_latency"] = (lat is None) or (lat <= g["latency_ms_max"])
    checks["G5_labels"] = bool(summary.get("labels_ok", True))
    return checks


def summarize_units(per_unit, cfg, labels_ok=True, ms_per_window=None, far_primary_key="far_first3"):
    """跨 test/hold 机组聚合（均值口径与 pilot v4c 相同：nanmean）。"""
    def _mean(key, units):
        vals = [per_unit[u][key] for u in units if key in per_unit[u] and per_unit[u][key] is not None]
        vals = [v for v in vals if not (isinstance(v, float) and np.isnan(v))]
        return float(np.mean(vals)) if vals else float("nan")
    test_units = [u for u in per_unit if per_unit[u].get("role") == "test"]
    all_units = list(per_unit.keys())
    s = {
        "auc_win_full_mean": _mean("auc_win_full", all_units),
        "auc_roll_full_mean": _mean("auc_roll_full", all_units),
        "auc_roll_late_mean": _mean("auc_roll_late", all_units),
        "auc_cycle_mean": _mean("auc_cycle", all_units),
        "auc_l_roll_late_mean": _mean("l_auc_roll_late", all_units),
        "n_detected": sum(1 for u in test_units if per_unit[u].get("detected")),
        "n_test_units": len(test_units),
        "labels_ok": labels_ok,
        "ms_per_window": ms_per_window,
    }
    # FAR 主口径：holdout（无 hold 时取全体）按配置协议
    far_key = {"post_warmup_qh": "far_post_warmup_qh", "first_n_cycles": "far_first3_insample",
               "cross_unit_first_n": "far_first3_cross"}.get(cfg["eval"]["far_protocol"], "far_first3_insample")
    far_units = [u for u in all_units if per_unit[u].get("role") in ("hold", "test")]
    s["far_primary_protocol"] = cfg["eval"]["far_protocol"]
    s["far_primary"] = _mean(far_key, far_units or all_units)
    s["early_deg_rate_mean"] = _mean("early_deg_rate", far_units or all_units)
    return s


def write_report(run_dir, cfg, run_id, per_unit, summary, checks, extras=None):
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(dict(run_id=run_id, summary=summary, gates=checks,
                       per_unit={str(k): _clean(v) for k, v in per_unit.items()},
                       extras=extras or {}), f, ensure_ascii=False, indent=1, default=str)
    lines = [f"# Run {run_id}", "", f"- config: `{cfg['_meta'].get('config_path')}`",
             f"- commit: {cfg['_meta'].get('commit', '?')}", "",
             "## 门判定", "", "| 门 | 结果 |", "|---|---|"]
    for k, v in checks.items():
        lines.append(f"| {k} | {'✅' if v else '❌'} |")
    lines += ["", "## 汇总", "", "```json", json.dumps(_clean(summary), ensure_ascii=False, indent=1, default=str), "```",
              "", "## 分机组", "", "```json",
              json.dumps({str(k): _clean(v) for k, v in per_unit.items()}, ensure_ascii=False, indent=1, default=str),
              "```", ""]
    verdict = "PASS" if all(checks.values()) else ("PARTIAL" if any(checks.values()) else "FAIL")
    lines += [f"## 判定：{verdict}（门细则见手册 §9；口径 ADR-0001）", ""]
    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return os.path.join(run_dir, "report.md"), verdict


def _clean(d):
    """numpy 标量 → python（json 序列化兼容）"""
    if isinstance(d, dict):
        return {k: _clean(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (np.floating,)):
        v = float(d)
        return None if np.isnan(v) else round(v, 6)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    if isinstance(d, float) and np.isnan(d):
        return None
    return d
