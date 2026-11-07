# -*- coding: utf-8 -*-
"""工况归一化（相似参数修正）对照实验脚本。

## 为什么有这个东西
Chronos-FRD 用工况 FiLM 吸收不同工况下传感器基线的差异（消融：去掉后综合分 -0.070，
是第二重要的改进）。答辩时几乎必然会被问：

    "燃气轮机性能试验里本来就有工况修正公式（ISO 2314 / ASME PTC 22 / DL/T 1066），
     为什么不直接用它把数据修正到参考工况，而要训一个 FiLM？"

本脚本就是那个对照臂。把传感器通道按相似参数（corrected parameters）折算到 ISO
参考工况后，再交给同一套检测流程，形成四臂对比：

    arm-A  none        原始通道（对应消融里的 noFiLM=0.831）
    arm-B  corrected   相似参数归一化（本脚本，纯物理、无参数、不需训练）
    arm-C  binmean     工况分箱去均值（config: q.detrend=bin_mean 的等价物）
    arm-D  film        现方案（工况向量 -> γ,β，0.901）

## 修正关系（相似理论 / 气路分析教科书口径）
    θ = T2 / T_ref(K)，δ = p_amb / p_ref
    换算转速  N   ->  N / sqrt(θ)
    换算流量  W   ->  W / (δ * sqrt(θ))
    压力      p   ->  p / δ
    温度      T   ->  T / θ
    T2 本身是参考量输入，不修正；Sm*(健康参数)不修正。

## 必须如实表述的边界
正式 ISO 2314 / ASME PTC 22 验收修正要用**厂家修正曲线**（出力随环温约 -0.5%/°C 之类），
本脚本做的是**不依赖厂家曲线的相似参数归一化**，属于"物理基线"，不是正式验收修正。
论文里写成"相似参数归一化基线"即可，不要写成"ISO 2314 修正"。

## 用法
    # 只用 numpy 做统计评估（不写 h5，不需要 h5py）
    python iso_condition_correction.py --h5 <N-CMAPSS.h5> --report-only

    # 生成修正后的 h5（结构与原文件一致，可直接被 data.path 指向）
    python iso_condition_correction.py --h5 <N-CMAPSS.h5> --out runs/iso/DS02_iso.h5

    # 单位不确定时显式指定（N-CMAPSS 官方 W 为 alt[ft] / T2[°R]）
    python iso_condition_correction.py --h5 x.h5 --out y.h5 --alt-unit ft --t2-unit R

依赖：numpy（必需）、h5py（仅读写 h5 时需要）。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------- 参考工况
ISO_T_REF_C = 15.0          # ISO 参考环温 °C
ISO_P_REF_KPA = 101.325     # ISO 参考大气压 kPa
ISO_RH_REF = 0.60           # ISO 参考相对湿度
T_REF_K = ISO_T_REF_C + 273.15


# ---------------------------------------------------------------- 大气/相似参数
def isa_pressure_kpa(alt_m: np.ndarray | float) -> np.ndarray | float:
    """ISA 标准大气：由海拔(m)推环境静压(kPa)。"""
    alt_m = np.asarray(alt_m, dtype=np.float64)
    if np.any(alt_m < -500.0) or np.any(alt_m > 20000.0):
        raise ValueError("海拔超出 ISA 适用范围 [-500, 20000] m")
    return ISO_P_REF_KPA * np.power(1.0 - 2.25577e-5 * alt_m, 5.25588)


def theta_from_t2(t2_k: np.ndarray) -> np.ndarray:
    """温度比 θ = T2 / T_ref(K)。"""
    t2_k = np.asarray(t2_k, dtype=np.float64)
    if np.any(t2_k <= 0):
        raise ValueError("T2 必须为正（开尔文）")
    return t2_k / T_REF_K


def delta_from_pressure(p_kpa: np.ndarray) -> np.ndarray:
    """压力比 δ = p_amb / p_ref。"""
    p_kpa = np.asarray(p_kpa, dtype=np.float64)
    if np.any(p_kpa <= 0):
        raise ValueError("环境压力必须为正")
    return p_kpa / ISO_P_REF_KPA


# ---------------------------------------------------------------- 工程经验系数
# 仅用于"出力/热耗率"这类整体性能量的粗略折算，与逐通道相似参数修正相互独立。
def k_temperature(t_c: float, sensitivity: float = -0.005) -> float:
    """出力温度修正系数：k = 1 + sensitivity*(T-15)，默认 -0.5%/°C。

    工程常用值，正式应用须换厂家修正曲线。
    """
    if not math.isfinite(t_c):
        raise ValueError("温度必须是有限数")
    return 1.0 + sensitivity * (t_c - ISO_T_REF_C)


def k_pressure(p_kpa: float) -> float:
    """出力压力修正系数：k = p / p_ref。"""
    if p_kpa <= 0:
        raise ValueError("压力必须为正")
    return p_kpa / ISO_P_REF_KPA


def k_humidity(rh: float, sensitivity: float = -0.001) -> float:
    """出力湿度修正系数（线性近似，影响很小）。"""
    if not 0.0 <= rh <= 1.0:
        raise ValueError("相对湿度必须在 [0,1]")
    return 1.0 + sensitivity * ((rh - ISO_RH_REF) * 100.0)


def combined_power_factor(t_c: float, p_kpa: float, rh: float = ISO_RH_REF) -> float:
    """修正后出力 = 实测出力 / (k_T·k_P·k_H)。"""
    k = k_temperature(t_c) * k_pressure(p_kpa) * k_humidity(rh)
    if k <= 0:
        raise ValueError("合成修正系数必须为正")
    return k


# ---------------------------------------------------------------- 通道分类
SPEED_PREFIX = ("N",)            # Nf / Nc / NRf / NRc
FLOW_PREFIX = ("W",)             # Wf / W24 ...
PRESSURE_PREFIX = ("P",)         # P2 / P15 / P21 / P24 / P30 / Ps30
TEMP_PREFIX = ("T",)             # T24 / T30 / T48 / T50
SKIP_EXACT = {"T2"}              # T2 是工况输入，不修正
SKIP_PREFIX = ("Sm",)            # 健康参数，不修正


def classify_channel(name: str) -> str:
    """返回 'speed' | 'flow' | 'pressure' | 'temperature' | 'skip'。"""
    n = str(name).strip()
    if n in SKIP_EXACT or n.startswith(SKIP_PREFIX):
        return "skip"
    for p in SPEED_PREFIX:
        if n.startswith(p):
            return "speed"
    for p in FLOW_PREFIX:
        if n.startswith(p):
            return "flow"
    for p in PRESSURE_PREFIX:
        if n.startswith(p):
            return "pressure"
    for p in TEMP_PREFIX:
        if n.startswith(p):
            return "temperature"
    return "skip"


def correct_channels(
    X: np.ndarray,
    names: Sequence[str],
    theta: np.ndarray,
    delta: np.ndarray,
    kinds: Sequence[str] | None = None,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """按相似参数逐通道归一化。X: (n,d)，theta/delta: (n,) 或标量。"""
    X = np.asarray(X, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    delta = np.asarray(delta, dtype=np.float64).reshape(-1)
    if X.ndim != 2:
        raise ValueError("X 必须是 (n, d) 二维数组")
    if len(names) != X.shape[1]:
        raise ValueError(f"names 长度 {len(names)} 与 X 列数 {X.shape[1]} 不一致")
    if theta.size not in (1, X.shape[0]) or delta.size not in (1, X.shape[0]):
        raise ValueError("theta/delta 必须是标量或与 X 行数一致")
    if theta.size == 1:
        theta = np.full(X.shape[0], float(theta.reshape(-1)[0]))
    if delta.size == 1:
        delta = np.full(X.shape[0], float(delta.reshape(-1)[0]))
    if np.any(theta <= 0) or np.any(delta <= 0):
        raise ValueError("theta/delta 必须为正")

    sqrt_t = np.sqrt(theta)
    out = X.copy()
    applied: Dict[str, str] = {}
    for j, nm in enumerate(names):
        kind = kinds[j] if kinds is not None else classify_channel(nm)
        if kind == "speed":
            out[:, j] = X[:, j] / sqrt_t
        elif kind == "flow":
            out[:, j] = X[:, j] / (delta * sqrt_t)
        elif kind == "pressure":
            out[:, j] = X[:, j] / delta
        elif kind == "temperature":
            out[:, j] = X[:, j] / theta
        else:
            applied[nm] = "skip"
            continue
        applied[nm] = kind
    return out, applied


# ---------------------------------------------------------------- 可检测性评估
def within_condition_variance(
    X: np.ndarray, cond: np.ndarray, n_bins: int = 8
) -> np.ndarray:
    """同一工况内的方差（cond 为 1D 工况标量，通常用 TRA 或 功率/转速代理）。

    做法：按 cond 分位分箱，箱内求每列标准差，再按箱样本数加权平均。
    返回 (d,) 的工况内平均标准差。
    """
    X = np.asarray(X, dtype=np.float64)
    cond = np.asarray(cond, dtype=np.float64).reshape(-1)
    if X.shape[0] != cond.shape[0]:
        raise ValueError("cond 长度必须与 X 行数一致")
    edges = np.quantile(cond, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if edges.size < 3:
        raise ValueError("工况取值过于集中，无法分箱")
    idx = np.clip(np.searchsorted(edges, cond, side="right") - 1, 0, edges.size - 2)
    num = np.zeros(X.shape[1])
    den = 0
    for b in range(edges.size - 1):
        m = idx == b
        if m.sum() < 2:
            continue
        num += X[m].std(axis=0, ddof=0) * m.sum()
        den += m.sum()
    return num / max(den, 1)


def variance_reduction_report(
    X_raw: np.ndarray,
    X_cor: np.ndarray,
    cond: np.ndarray,
    names: Sequence[str],
    n_bins: int = 8,
) -> List[dict]:
    """逐通道：工况内标准差 修正前 -> 修正后，以及下降比例。

    这是"物理修正是否真的抹平了工况差异"的直接证据，不需要训练任何模型。
    """
    sd_raw = within_condition_variance(X_raw, cond, n_bins)
    sd_cor = within_condition_variance(X_cor, cond, n_bins)
    rows = []
    for j, nm in enumerate(names):
        before = float(sd_raw[j])
        after = float(sd_cor[j])
        ratio = float(after / before) if before > 0 else float("nan")
        rows.append(
            dict(channel=str(nm), sd_before=before, sd_after=after, ratio=ratio,
                 kind=classify_channel(nm))
        )
    return rows


# ---------------------------------------------------------------- 单位推断
def _looks_like_feet(alt: np.ndarray) -> bool:
    return float(np.nanmax(np.abs(alt))) > 20000.0


def _looks_like_rankine(t2: np.ndarray) -> bool:
    return float(np.nanmedian(t2)) > 350.0


def to_kelvin(t2: np.ndarray, unit: str) -> np.ndarray:
    t2 = np.asarray(t2, dtype=np.float64)
    u = unit.upper()
    if u == "R":
        return t2 * 5.0 / 9.0
    if u == "K":
        return t2
    if u == "C":
        return t2 + 273.15
    raise ValueError("t2-unit 只能是 R / K / C")


def to_meters(alt: np.ndarray, unit: str) -> np.ndarray:
    alt = np.asarray(alt, dtype=np.float64)
    u = unit.lower()
    if u == "ft":
        return alt * 0.3048
    if u == "m":
        return alt
    raise ValueError("alt-unit 只能是 ft / m")


# ---------------------------------------------------------------- h5 读写
def _load_h5(path: str) -> dict:
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        for sp in ("dev", "test"):
            out[f"X_{sp}"] = f[f"X_s_{sp}"][:].astype(np.float64)
            out[f"W_{sp}"] = f[f"W_{sp}"][:].astype(np.float64)
        out["names"] = [x.decode() if isinstance(x, bytes) else str(x) for x in f["X_s_var"][:]]
        out["wnames"] = [x.decode() if isinstance(x, bytes) else str(x) for x in f["W_var"][:]]
    return out


def _write_h5(src: str, dst: str, corrected: Dict[str, np.ndarray]) -> None:
    import h5py
    with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
        for k in f.keys():
            if k == "X_s_dev":
                g.create_dataset(k, data=corrected["dev"].astype(np.float32))
            elif k == "X_s_test":
                g.create_dataset(k, data=corrected["test"].astype(np.float32))
            else:
                f.copy(k, g)


def _pick(wnames: Sequence[str], candidates: Iterable[str]) -> int | None:
    low = [w.lower() for w in wnames]
    for c in candidates:
        if c.lower() in low:
            return low.index(c.lower())
    return None


def conditions_from_W(W: np.ndarray, wnames: Sequence[str],
                      alt_unit: str | None, t2_unit: str | None) -> Tuple[np.ndarray, np.ndarray, dict]:
    """从 W 矩阵取出 alt/T2 并换算为 θ、δ。返回 (theta, delta, meta)。"""
    i_alt = _pick(wnames, ("alt", "altitude", "h"))
    i_t2 = _pick(wnames, ("T2", "t2"))
    if i_alt is None or i_t2 is None:
        raise KeyError(f"W 中找不到 alt/T2，实际通道名={list(wnames)}")

    alt = W[:, i_alt]
    t2 = W[:, i_t2]
    au = alt_unit or ("ft" if _looks_like_feet(alt) else "m")
    tu = t2_unit or ("R" if _looks_like_rankine(t2) else "K")
    alt_m = to_meters(alt, au)
    t2_k = to_kelvin(t2, tu)
    theta = theta_from_t2(t2_k)
    delta = delta_from_pressure(isa_pressure_kpa(alt_m))
    meta = dict(alt_channel=wnames[i_alt], t2_channel=wnames[i_t2],
                alt_unit=au, t2_unit=tu,
                alt_range=[float(np.nanmin(alt)), float(np.nanmax(alt))],
                t2_range=[float(np.nanmin(t2)), float(np.nanmax(t2))],
                theta_range=[float(theta.min()), float(theta.max())],
                delta_range=[float(delta.min()), float(delta.max())])
    return theta, delta, meta


# ---------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="N-CMAPSS 工况归一化（相似参数修正）")
    ap.add_argument("--h5", required=True, help="N-CMAPSS h5 路径")
    ap.add_argument("--out", default=None, help="输出 h5（结构同原文件）")
    ap.add_argument("--report-only", action="store_true", help="只打印统计，不写 h5")
    ap.add_argument("--cond", default="TRA", help="分箱用的工况通道名（W 列），默认 TRA")
    ap.add_argument("--bins", type=int, default=8)
    ap.add_argument("--alt-unit", default=None, choices=[None, "ft", "m"])
    ap.add_argument("--t2-unit", default=None, choices=[None, "R", "K", "C"])
    ap.add_argument("--json", default=None, help="统计结果另存 json")
    args = ap.parse_args(argv)

    d = _load_h5(args.h5)
    names = d["names"]
    report: dict = {"h5": args.h5, "channels": {}, "conditions": {}}
    corrected: Dict[str, np.ndarray] = {}

    for sp in ("dev", "test"):
        theta, delta, meta = conditions_from_W(d[f"W_{sp}"], d["wnames"],
                                              args.alt_unit, args.t2_unit)
        Xc, kinds = correct_channels(d[f"X_{sp}"], names, theta, delta)
        corrected[sp] = Xc

        i_cond = _pick(d["wnames"], (args.cond, "TRA", "alt"))
        cond = d[f"W_{sp}"][:, i_cond if i_cond is not None else 0]
        rows = variance_reduction_report(d[f"X_{sp}"], Xc, cond, names, args.bins)

        report["conditions"][sp] = meta
        report["channels"][sp] = dict(
            corrected={k: v for k, v in kinds.items() if v != "skip"},
            skipped=[k for k, v in kinds.items() if v == "skip"],
            variance=rows,
        )
        ratios = [r["ratio"] for r in rows if r["kind"] != "skip" and math.isfinite(r["ratio"])]
        print(f"[{sp}] theta=[{meta['theta_range'][0]:.3f},{meta['theta_range'][1]:.3f}] "
              f"delta=[{meta['delta_range'][0]:.3f},{meta['delta_range'][1]:.3f}] "
              f"alt_unit={meta['alt_unit']} t2_unit={meta['t2_unit']}")
        for r in rows:
            if r["kind"] == "skip":
                continue
            print(f"    {r['channel']:<8s} {r['kind']:<11s} "
                  f"sd {r['sd_before']:.4g} -> {r['sd_after']:.4g}  ratio={r['ratio']:.3f}")
        if ratios:
            print(f"    >>> 工况内标准差平均下降 {100 * (1 - float(np.mean(ratios))):.1f}% "
                  f"（{len(ratios)} 个通道）")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"统计已写入 {args.json}")

    if not args.report_only:
        if not args.out:
            ap.error("需要 --out 或 --report-only")
        _write_h5(args.h5, args.out, corrected)
        print(f"已写出修正后 h5：{args.out}")
        print("接入方式：把 configs/*.yaml 的 data.path 指向该文件，其余流程不变。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
