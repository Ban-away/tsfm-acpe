# -*- coding: utf-8 -*-
"""检修重置（水洗 / 换件）注入实验脚本。

## 为什么有这个东西
《真实燃机数据适用性分析》Test3 写的是"长期非平稳 —— 无应对机制"：

    "数月尺度存在老化漂移、检修重置（清洗/换件）导致基线突变，
     当前方法 = 一次性训练 + 固定基线 → 月级部署后'正常'过时 → 健康数据持续误报。"

这是已知缺口，答辩时是弱点。本脚本把它变成可量化实验：在 run-to-failure 序列上
按指定周期注入"水洗式"基线重置（退化量阶跃恢复 recovery 比例，之后按原速率再退化），
统计三件事：

    1) 漂移期告警率（固定基线在慢漂移下累积多少误报）
    2) 重置后的告警率变化（清洗是否让误报回落）
    3) 重置点的阶跃冲击 step_z（导数/残差突变类检测器会不会把重置误判为故障）

## 模型（务必如实表述为"工程近似"）
    x(t) = base + d(t)·v
    d(t)：沿退化方向 v 的标量退化量（健康段基线 + PC1 主方向估计）
    水洗事件 e：对 t >= e 平移 -recovery·d(e⁻)·v
    物理含义：积垢/结焦被清洗 → 效率台阶式回升 → 继续恶化

## 用法
    python baseline_reset_injection.py --demo
    python baseline_reset_injection.py --npy x.npy --events 150,300 --recovery 0.5 \
        --out x_washed.npy --json summary.json
    python baseline_reset_injection.py --npy x.npy --events 150,300 --eval-only

依赖：numpy。
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------- 退化方向估计
def estimate_baseline_and_direction(
    x: np.ndarray, healthy_rows: int = 100, late_frac: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """早期健康段估基线，全程 PC1 估退化方向（符号对齐到寿命末期）。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError("x 必须是 (n,) 或 (n, d)")
    n = x.shape[0]
    if healthy_rows < 5 or healthy_rows >= n:
        raise ValueError("healthy_rows 必须 >=5 且小于序列长度")
    base = x[:healthy_rows].mean(axis=0)
    d = x - base
    _, _, Vt = np.linalg.svd(d - d.mean(axis=0), full_matrices=False)
    v = Vt[0]
    late = max(10, int(n * late_frac))
    if float(np.dot(d[-late:].mean(axis=0), v)) < 0:
        v = -v
    nrm = float(np.linalg.norm(v))
    if nrm == 0:
        raise ValueError("主方向为零，序列近似常数")
    return base, v / nrm


def degradation_level(x: np.ndarray, base: np.ndarray, v: np.ndarray) -> np.ndarray:
    """沿退化方向的标量退化量 d(t)。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return (x - base) @ v


# ---------------------------------------------------------------- 注入
def inject_water_wash(
    x: np.ndarray,
    events: Sequence[int],
    recovery: float = 0.5,
    healthy_rows: int = 100,
) -> tuple[np.ndarray, dict]:
    """在 events（行索引）处注入水洗式基线重置。recovery ∈ (0,1] 为清除比例。"""
    if not 0.0 < recovery <= 1.0:
        raise ValueError("recovery 必须在 (0, 1]")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]

    ev = sorted({int(e) for e in events if 0 < int(e) < n})
    if not ev:
        raise ValueError("events 为空或不落在 (0, n) 内")

    base, v = estimate_baseline_and_direction(x, healthy_rows)
    out = x.copy()
    info = {"recovery": recovery, "healthy_rows": healthy_rows, "events": []}

    for e in ev:
        level_before = float((out[e - 1] - base) @ v)
        applied = recovery * level_before
        out[e:] -= applied * v
        level_after = float((out[e] - base) @ v)
        info["events"].append(
            dict(row=int(e), level_before=level_before, level_after=level_after,
                 applied=applied,
                 removed=level_before - level_after)
        )
    return out, info


# ---------------------------------------------------------------- 误报/突变评估
def alarm_series(residual: np.ndarray, k: float = 3.0, healthy_rows: int = 100) -> np.ndarray:
    """健康段 μ+kσ 阈值下的布尔告警序列。"""
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    if r.size <= healthy_rows:
        raise ValueError("序列过短")
    mu = float(r[:healthy_rows].mean())
    sd = float(r[:healthy_rows].std(ddof=0)) or 1e-12
    return r > mu + k * sd


def reset_impact(
    residual: np.ndarray,
    events: Sequence[int],
    halfwin: int = 20,
    k: float = 3.0,
    healthy_rows: int = 100,
) -> dict:
    """重置事件的影响：告警率前后对比 + 阶跃冲击。

    step_z = |Δr(e)| / std(Δr 健康段)：衡量重置造成的突变有多"像异常"。
    导数类 / 残差阈值类检测器会把它当故障，这就是重置的真实代价。
    """
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    alarms = alarm_series(r, k=k, healthy_rows=healthy_rows)
    n = r.size
    ev = sorted({int(e) for e in events if 0 <= int(e) < n})
    if not ev:
        raise ValueError("events 不落在序列范围内")

    dr = np.diff(r[: max(healthy_rows, 10)])
    sd_dr = float(np.std(dr, ddof=0)) or 1e-12

    rows = []
    for e in ev:
        lo, hi = max(0, e - halfwin), min(n, e)
        pre_rate = float(alarms[lo:hi].mean()) if hi > lo else float("nan")
        post_lo, post_hi = min(n, e + 1), min(n, e + 1 + halfwin)
        post_rate = float(alarms[post_lo:post_hi].mean()) if post_hi > post_lo else float("nan")
        step = float(abs(r[e] - r[e - 1])) if e > 0 else float("nan")
        rows.append(dict(row=int(e), alarm_rate_pre=pre_rate, alarm_rate_post=post_rate,
                         step=step, step_z=step / sd_dr))

    drift_rate = float(alarms[healthy_rows:max(ev[0], healthy_rows)].mean()) \
        if max(ev[0], healthy_rows) > healthy_rows else float("nan")

    return dict(n=int(n), halfwin=int(halfwin), k=float(k),
                drift_period_alarm_rate=drift_rate,
                mean_step_z=float(np.nanmean([x["step_z"] for x in rows])),
                max_step_z=float(np.nanmax([x["step_z"] for x in rows])),
                events=rows)


# ---------------------------------------------------------------- 演示
def make_demo_series(n: int = 400, d: int = 3, seed: int = 0) -> np.ndarray:
    """合成含渐变退化的多通道序列。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n)
    vec = np.array([1.0, 0.6, -0.4][:d])
    direction = vec / np.linalg.norm(vec)
    base = np.array([10.0, 5.0, 3.0][:d])
    return base + np.outer(3.0 * t ** 1.5, direction) + rng.normal(0, 0.02, size=(n, d))


def _demo() -> int:
    x = make_demo_series()
    events = [150, 300]
    xw, info = inject_water_wash(x, events, recovery=0.5)
    base, v = estimate_baseline_and_direction(x)
    lv_before = degradation_level(x, base, v)
    lv_after = degradation_level(xw, base, v)

    print("=== 注入结果 ===")
    for e in info["events"]:
        print(f"  event@{e['row']:>4d}  level {e['level_before']:.3f} -> {e['level_after']:.3f}"
              f"  (清除 {e['removed']:.3f})")
    print(f"  末点退化量：原 {lv_before[-1]:.3f} -> 注入后 {lv_after[-1]:.3f}")

    print("\n=== 固定基线的代价 ===")
    for tag, lv in (("未注入（纯漂移）", lv_before), ("注入水洗后", lv_after)):
        imp = reset_impact(lv, events)
        print(f"  {tag}: 漂移期告警率 {imp['drift_period_alarm_rate']:.3f}，"
              f"事件处 step_z 均值 {imp['mean_step_z']:.1f}（最大 {imp['max_step_z']:.1f}）")
        for e in imp["events"]:
            print(f"      event@{e['row']:>4d} 告警率 {e['alarm_rate_pre']:.3f} -> "
                  f"{e['alarm_rate_post']:.3f}, step_z={e['step_z']:.1f}")

    print("\n=== 扫描 recovery（k=3.0）===")
    print("  recovery  step_z均值  重置后告警率  漂移期告警率")
    for rec in (0.25, 0.5, 0.75, 1.0):
        xr, _ = inject_water_wash(x, events, recovery=rec)
        lv = degradation_level(xr, base, v)
        imp = reset_impact(lv, events)
        post = float(np.nanmean([e["alarm_rate_post"] for e in imp["events"]]))
        print(f"  {rec:>8.2f}  {imp['mean_step_z']:>9.1f}  {post:>12.3f}  "
              f"{imp['drift_period_alarm_rate']:>12.3f}")
    return 0


# ---------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="检修重置（水洗）注入与误报评估")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--npy", default=None)
    ap.add_argument("--events", default="", help="逗号分隔行索引，如 150,300")
    ap.add_argument("--recovery", type=float, default=0.5)
    ap.add_argument("--healthy-rows", type=int, default=100)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--halfwin", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    if args.demo:
        return _demo()
    if not args.npy:
        ap.error("需要 --demo 或 --npy")

    x = np.load(args.npy)
    events = [int(s) for s in args.events.split(",") if s.strip()]
    if not events:
        ap.error("--events 不能为空")

    xw, info = inject_water_wash(x, events, args.recovery, args.healthy_rows)
    base, v = estimate_baseline_and_direction(x, args.healthy_rows)
    lv_before = degradation_level(x, base, v)
    lv_after = degradation_level(xw, base, v)

    summary = dict(input=args.npy, recovery=args.recovery, inject=info,
                   before=reset_impact(lv_before, events, args.halfwin, args.k, args.healthy_rows),
                   after=reset_impact(lv_after, events, args.halfwin, args.k, args.healthy_rows))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if not args.eval_only:
        out = args.out or args.npy.replace(".npy", "_washed.npy")
        np.save(out, xw)
        print(f"已写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
