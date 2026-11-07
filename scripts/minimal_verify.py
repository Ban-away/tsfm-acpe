# -*- coding: utf-8 -*-
"""最小实验验证器：三步验证链，每步带预承诺门判定。

步骤① ν-only（CPU，无 GPU/权重）→ DP1 回归门（ν vs pilot v4c ≤0.03）
步骤② M0 基线（GPU，21 分位 Chronos-2）→ 基线数字记录
步骤③ M1a（GPU，ν 协变量，零参）→ DP2 信号门（z' delta ≥+0.02）

用法（服务器）：
  python scripts/minimal_verify.py --h5 <DS02.h5> [--model <chronos-2>] [--step all|1|2|3]

  --step 1   仅 ν-only（CPU，不需要 --model）
  --step 2   M0 基线（需 --model + GPU）
  --step 3   M1a（需 --model + GPU）
  --step all 三步顺序执行（①过门才走②，②过才走③）

输出：runs/minimal/<run_id>/{metrics.json,report.md} + 控制台门判定摘要。
"""
import argparse
import json
import os
import subprocess
import sys

# Pilot v4c 参考数字（stride 60，七轮最终轮，Pilot验证报告.md 存档）
PILOT_REF = {
    "auc_roll_late": {11: 0.720, 14: 0.756, 15: 0.602, 20: 0.598},
    "test_units": [11, 14, 15],
    "hold_unit": 20,
    "far_holdout": 0.1159,
    "ms_per_window": 8,
}
DP1_TOL = 0.03       # ν 回归容差
DP2_SIGNAL = 0.02    # M1a z' delta 信号阈值


def _load_metrics(run_dir):
    p = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _mean_auc_late(metrics):
    if not metrics:
        return None
    s = metrics.get("summary", {})
    v = s.get("auc_roll_late_mean")
    return v


def check_dp1(metrics):
    """DP1 回归门：各 test 机 ν 滚动 AUC 后期 与 pilot v4c 差 ≤0.03。"""
    per_unit = metrics.get("per_unit", {}) if metrics else {}
    results, all_pass = {}, True
    for u in PILOT_REF["test_units"]:
        key = str(u)
        ref = PILOT_REF["auc_roll_late"][u]
        if key not in per_unit:
            results[u] = {"status": "MISSING", "ref": ref}
            all_pass = False
            continue
        val = per_unit[key].get("auc_roll_late")
        if val is None:
            results[u] = {"status": "NULL", "ref": ref}
            all_pass = False
        else:
            delta = abs(val - ref)
            passed = delta <= DP1_TOL
            results[u] = {"val": round(val, 4), "ref": ref, "delta": round(delta, 4), "pass": passed}
            all_pass &= passed
    return {"gate": "DP1 回归", "pass": all_pass, "tol": DP1_TOL, "per_unit": results}


def check_dp2_signal(metrics_m0, metrics_m1a):
    """DP2 信号门：M1a vs M0 的 z' 滚动 AUC 后期均值 delta ≥+0.02。"""
    m0 = _mean_auc_late(metrics_m0)
    m1a = _mean_auc_late(metrics_m1a)
    delta = (m1a - m0) if (m0 is not None and m1a is not None) else None
    signal = delta is not None and delta >= DP2_SIGNAL
    return {"gate": "DP2 信号", "signal": signal, "threshold": DP2_SIGNAL,
            "m0_auc_roll_late_mean": m0, "m1a_auc_roll_late_mean": m1a,
            "delta": round(delta, 4) if delta is not None else None,
            "interpretation": (
                "z' 获得渐变敏感性→MetaRef 被 ICL 利用→辅助头保持关闭，继续 T1 训练" if signal else
                "z' 无显著增益→跑 DP2 预检（冻结表示只训辅助头）区分摄取/利用问题" if delta is not None else
                "数据缺失，无法判定")}


def run_step(step_name, config, overrides, run_id, python_bin="python"):
    """用 subprocess 跑 tsfm_acpe.run，返回 run 目录路径。"""
    cmd = [python_bin, "-m", "tsfm_acpe.run", "--config", config, "--run-id", run_id, "--ledger"]
    for k, v in overrides.items():
        cmd += ["-o", f"{k}={v}"]
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    print(f"\n{'='*60}\n步骤 {step_name}: {' '.join(cmd[:6])}...\n{'='*60}")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    print(r.stdout[-2000:] if len(r.stdout) > 2000 else r.stdout)
    if r.returncode != 0:
        print(f"[FAILED] exit={r.returncode}\n{r.stderr[-500:]}")
        return None
    run_dir = os.path.join("runs", "minimal", run_id)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="DS02 h5 路径")
    ap.add_argument("--model", default=None, help="Chronos-2 权重路径（步骤②③需要）")
    ap.add_argument("--step", default="all", choices=["all", "1", "2", "3"])
    ap.add_argument("--python", default="/root/miniconda3/bin/python" if os.path.exists("/root/miniconda3/bin/python") else "python")
    a = ap.parse_args()

    date_tag = subprocess.run(["date", "+%Y%m%d"], capture_output=True, text=True).stdout.strip()
    results = {}

    # ---- 步骤① ν-only（CPU） ----
    if a.step in ("all", "1"):
        rid = f"MIN-S1-nuonly-{date_tag}"
        rd = run_step("① ν-only", "configs/minimal_verify.yaml",
                      {"data.path": a.h5}, rid, a.python)
        m = _load_metrics(rd) if rd else None
        dp1 = check_dp1(m)
        results["step1"] = {"run_id": rid, "run_dir": rd, "metrics": m is not None, "dp1": dp1}
        print(f"\n{'─'*40}\nDP1 回归门: {'✅ PASS' if dp1['pass'] else '❌ FAIL'}\n{'─'*40}")
        for u, r in dp1["per_unit"].items():
            print(f"  u{u}: {r}")
        if a.step == "all" and not dp1["pass"]:
            print("\n DP1 不过——停链排查 ν 计算（参考段/分箱/detrend），不继续步骤②③。")
            _write_summary(results)
            return
        if a.step == "1":
            _write_summary(results)
            return

    # ---- 步骤② M0 基线（GPU） ----
    if a.step in ("all", "2"):
        if not a.model:
            print("步骤②需要 --model <chronos-2 路径>")
            if a.step == "all":
                _write_summary(results)
            return
        rid = f"MIN-S2-m0-{date_tag}"
        rd = run_step("② M0 基线", "configs/m0.yaml",
                      {"data.path": a.h5, "l.model": a.model, "window.stride": 60}, rid, a.python)
        m0 = _load_metrics(rd) if rd else None
        results["step2"] = {"run_id": rid, "run_dir": rd, "metrics": m0 is not None,
                            "auc_roll_late_mean": _mean_auc_late(m0)}
        print(f"\nM0 基线 auc_roll_late_mean = {_mean_auc_late(m0)}")
        if a.step == "2":
            _write_summary(results)
            return

    # ---- 步骤③ M1a（GPU，零参） ----
    if a.step in ("all", "3"):
        if not a.model:
            print("步骤③需要 --model <chronos-2 路径>")
            _write_summary(results)
            return
        rid = f"MIN-S3-m1a-{date_tag}"
        rd = run_step("③ M1a", "configs/m1.yaml",
                      {"data.path": a.h5, "l.model": a.model, "window.stride": 60,
                       "m1.lora": False, "m1.metaref": True, "m1.type_cov": False, "m1.aux": False}, rid, a.python)
        m1a = _load_metrics(rd) if rd else None
        m0_metrics = _load_metrics(results.get("step2", {}).get("run_dir", "")) if results.get("step2") else None
        dp2 = check_dp2_signal(m0_metrics, m1a)
        results["step3"] = {"run_id": rid, "run_dir": rd, "metrics": m1a is not None, "dp2": dp2}
        print(f"\n{'─'*40}\nDP2 信号门: {'✅ SIGNAL' if dp2['signal'] else '❌ NO SIGNAL'}\n{'─'*40}")
        print(f"  M0 auc_roll_late_mean = {dp2['m0_auc_roll_late_mean']}")
        print(f"  M1a auc_roll_late_mean = {dp2['m1a_auc_roll_late_mean']}")
        print(f"  delta = {dp2['delta']}")
        print(f"  → {dp2['interpretation']}")

    _write_summary(results)


def _write_summary(results):
    p = os.path.join("runs", "minimal", "summary.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=str)
    print(f"\n摘要写出: {p}")


if __name__ == "__main__":
    main()
