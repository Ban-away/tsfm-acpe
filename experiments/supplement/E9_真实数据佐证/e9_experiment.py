# -*- coding: utf-8 -*-
"""E9 实验脚本：四源真实燃机数据相似参数归一化验证。

验证目标：相似参数归一化（N/√θ、W/(δ√θ)、p/δ、T/θ）在真实燃机数据上
是否降低"环境→功率"的分散度，为 E3-B 臂提供真实工业佐证。

四源数据：
1. UCI 525 燃机排放（意大利真实电厂，2011-2015，36733行×11列）
2. Zenodo 三机组（3台真实燃机，环境→功率）
3. UCI 294 CCPP（联合循环电厂，环境→功率）
4. UCI 316 CODLAG（舰船燃机推进，16参数多工况）

输出：/root/autodl-tmp/code/experiments/supplement/E9_真实数据佐证/e9_normalization_results.json
"""
import json
import os
import sys
import numpy as np
import pandas as pd

sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", errors="replace")

# ISO 参考工况
T_REF_K = 288.15  # 15°C
P_REF_KPA = 101.325  # kPa
P_REF_MB = 1013.25  # millibar

REAL_DIR = "/root/autodl-tmp/data/real"
OUT = "/root/autodl-tmp/code/experiments/supplement/E9_真实数据佐证/e9_normalization_results.json"


def corrected_params(T_ambient_C, P_ambient):
    """计算相似参数 θ, δ。

    T_ambient_C: 环境温度 °C
    P_ambient: 环境压力（自动判断单位 kPa 或 millibar）
    """
    theta = (T_ambient_C + 273.15) / T_REF_K
    if np.median(P_ambient) > 500:  # millibar
        delta = P_ambient / P_REF_MB
    else:  # kPa
        delta = P_ambient / P_REF_KPA
    return theta, delta


def dispersion_stats(x):
    """计算分散度指标：std、CV(变异系数)、IQR/median。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return {"n": len(x), "std": None, "cv": None, "iqr_ratio": None}
    std = float(np.std(x))
    mean = float(np.mean(x))
    cv = std / mean if abs(mean) > 1e-10 else None
    q1, q3 = np.percentile(x, [25, 75])
    median = float(np.median(x))
    iqr_ratio = (q3 - q1) / median if abs(median) > 1e-10 else None
    return {"n": int(len(x)), "std": round(std, 4), "cv": round(cv, 4) if cv else None,
            "iqr_ratio": round(iqr_ratio, 4) if iqr_ratio else None}


def process_uci525():
    """UCI 525：AT/AP/AH → TEY（功率），验证归一化降低功率分散度。"""
    print("\n[UCI525] 加载五年数据...")
    frames = []
    for year in range(2011, 2016):
        fp = f"{REAL_DIR}/UCI525/gt_{year}.csv"
        if os.path.exists(fp):
            df = pd.read_csv(fp)
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(f"  合并: {df.shape}, 列: {list(df.columns)}")

    # 变量: AT(°C), AP(mbar), AH(%), AFDP, GTEP, TIT, TAT, TEY(MW), CDP, CO, NOX
    AT = df["AT"].values  # 环境温度 °C
    AP = df["AP"].values  # 环境压力 mbar
    TEY = df["TEY"].values  # 涡轮功率 MW

    theta, delta = corrected_params(AT, AP)

    # 归一化功率: TEY / δ（功率与大气压力近似线性）
    TEY_corr = TEY / delta

    # 按环境温度分箱，比较各箱内功率分散度
    bins = [-np.inf, 0, 5, 10, 15, 20, 25, 30, 35, np.inf]
    bin_labels = ["<0", "0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", ">35"]
    df["AT_bin"] = pd.cut(AT, bins=bins, labels=bin_labels)
    df["theta"] = theta
    df["delta"] = delta
    df["TEY_corr"] = TEY_corr

    # 全局分散度对比
    before = dispersion_stats(TEY)
    after = dispersion_stats(TEY_corr)
    print(f"  全局功率分散度: 归一化前 std={before['std']}, CV={before['cv']} → 归一化后 std={after['std']}, CV={after['cv']}")
    cv_reduction = (1 - after["cv"] / before["cv"]) * 100 if before["cv"] and after["cv"] else None
    print(f"  CV下降: {cv_reduction:.1f}%" if cv_reduction else "  CV下降: N/A")

    # 逐箱分散度
    bin_results = {}
    for label in bin_labels:
        sub = df[df["AT_bin"] == label]
        if len(sub) < 10:
            continue
        b = dispersion_stats(sub["TEY"].values)
        a = dispersion_stats(sub["TEY_corr"].values)
        bin_results[label] = {"n": len(sub), "before_cv": b["cv"], "after_cv": a["cv"]}

    return {
        "source": "UCI525_意大利真实燃机电厂",
        "n_samples": len(df),
        "years": "2011-2015",
        "variables": "AT/AP/AH → TEY(功率)",
        "global_before": before,
        "global_after": after,
        "cv_reduction_pct": round(cv_reduction, 2) if cv_reduction else None,
        "per_bin": bin_results,
    }


def process_zenodo3():
    """Zenodo 三机组：环境→功率，跨机组一致性。"""
    print("\n[Zenodo3] 加载三机组数据...")
    fp = f"{REAL_DIR}/Zenodo3units/Data_repository.xlsx"
    if not os.path.exists(fp):
        return {"source": "Zenodo三机组", "error": "文件不存在"}
    xls = pd.ExcelFile(fp)
    print(f"  sheets: {xls.sheet_names}")

    results = {}
    for sheet in xls.sheet_names:
        df = pd.read_excel(fp, sheet_name=sheet)
        print(f"  {sheet}: {df.shape}, 列: {list(df.columns)[:8]}...")
        results[sheet] = {"n_rows": len(df), "n_cols": df.shape[1], "columns": list(df.columns)}
    return {"source": "Zenodo三机组", "sheets": results}


def process_ccpp():
    """UCI 294 CCPP：AT/V/AP/RH → PE（功率）。"""
    print("\n[CCPP] 加载联合循环电厂数据...")
    fp = f"{REAL_DIR}/CCPP/ccpp.csv"
    if not os.path.exists(fp):
        return {"source": "UCI294_CCPP", "error": "文件不存在"}
    df = pd.read_csv(fp)
    print(f"  shape: {df.shape}, 列: {list(df.columns)}")

    # 列: AT(°C), V(排气速度 m/s), AP(mbar), RH(%), PE(功率 MW)
    AT = df["AT"].values
    AP = df["AP"].values
    PE = df["PE"].values

    theta, delta = corrected_params(AT, AP)
    PE_corr = PE / delta

    before = dispersion_stats(PE)
    after = dispersion_stats(PE_corr)
    cv_reduction = (1 - after["cv"] / before["cv"]) * 100 if before["cv"] and after["cv"] else None
    print(f"  功率分散度: CV {before['cv']} → {after['cv']} (下降 {cv_reduction:.1f}%)" if cv_reduction else "  N/A")

    return {
        "source": "UCI294_CCPP_联合循环电厂",
        "n_samples": len(df),
        "variables": "AT/V/AP/RH → PE(功率)",
        "global_before": before,
        "global_after": after,
        "cv_reduction_pct": round(cv_reduction, 2) if cv_reduction else None,
    }


def process_codlag():
    """UCI 316 CODLAG：舰船燃机推进，多工况。"""
    print("\n[CODLAG] 加载舰船燃机数据...")
    fp = f"{REAL_DIR}/CODLAG/UCI CBM Dataset/data.txt"
    if not os.path.exists(fp):
        return {"source": "UCI316_CODLAG", "error": "文件不存在"}
    # CODLAG data.txt 是空格分隔
    df = pd.read_csv(fp, sep=r"\s+", header=None)
    print(f"  shape: {df.shape}")

    # 读取 Features.txt 获取列名
    feat_fp = f"{REAL_DIR}/CODLAG/UCI CBM Dataset/Features.txt"
    if os.path.exists(feat_fp):
        with open(feat_fp, "r") as f:
            features_text = f.read()
        print(f"  Features.txt 内容:\n{features_text[:500]}")

    return {
        "source": "UCI316_CODLAG_舰船燃机推进",
        "n_samples": len(df),
        "n_cols": df.shape[1],
        "features_text": features_text[:800] if os.path.exists(feat_fp) else None,
    }


def main():
    print("=" * 60)
    print("E9: 四源真实燃机数据相似参数归一化验证")
    print("=" * 60)

    results = {}
    try:
        results["uci525"] = process_uci525()
    except Exception as e:
        results["uci525"] = {"error": str(e)}
        print(f"  ERROR: {e}")

    try:
        results["zenodo3"] = process_zenodo3()
    except Exception as e:
        results["zenodo3"] = {"error": str(e)}
        print(f"  ERROR: {e}")

    try:
        results["ccpp"] = process_ccpp()
    except Exception as e:
        results["ccpp"] = {"error": str(e)}
        print(f"  ERROR: {e}")

    try:
        results["codlag"] = process_codlag()
    except Exception as e:
        results["codlag"] = {"error": str(e)}
        print(f"  ERROR: {e}")

    # 汇总
    print("\n" + "=" * 60)
    print("汇总")
    print("=" * 60)
    summary = {
        "experiment": "E9_真实数据相似参数归一化验证",
        "date": "2026-11-07",
        "results": results,
    }
    for k, v in results.items():
        if "cv_reduction_pct" in v and v["cv_reduction_pct"] is not None:
            print(f"  {k}: CV下降 {v['cv_reduction_pct']}%")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {OUT}")


if __name__ == "__main__":
    main()
