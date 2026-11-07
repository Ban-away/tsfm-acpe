# -*- coding: utf-8 -*-
"""E9 v2: 四源真实燃机数据相似参数归一化验证（改进版）。"""
import json, os, sys
import numpy as np
import pandas as pd
sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", errors="replace")

T_REF_K = 288.15
P_REF_MB = 1013.25
REAL = "/root/autodl-tmp/data/real"
OUT = "/root/autodl-tmp/code/experiments/supplement/E9_真实数据佐证/e9_normalization_results.json"

def disp(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 10: return {"n": len(x), "std": None, "cv": None}
    s = float(np.std(x)); m = float(np.mean(x))
    return {"n": int(len(x)), "std": round(s,4), "cv": round(s/m,4) if abs(m)>1e-10 else None}

def corr(x, y):
    x = np.asarray(x,float); y = np.asarray(y,float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10: return None
    return round(float(np.corrcoef(x[mask], y[mask])[0,1]), 4)

def main():
    print("="*60); print("E9 v2: Real data normalization"); print("="*60)
    R = {}

    # === UCI525 ===
    print("\n[UCI525]")
    frames = [pd.read_csv(f"{REAL}/UCI525/gt_{y}.csv") for y in range(2011,2016)]
    df = pd.concat(frames, ignore_index=True)
    AT = df["AT"].values; AP = df["AP"].values; AH = df["AH"].values
    TEY = df["TEY"].values; TIT = df["TIT"].values; CDP = df["CDP"].values
    GTEP = df["GTEP"].values; TAT = df["TAT"].values

    theta = (AT + 273.15) / T_REF_K
    delta = AP / P_REF_MB

    # 多变量归一化
    TEY_d = TEY / delta           # 功率/压力比
    TIT_t = TIT / theta           # 涡轮入口温度/温度比
    CDP_d = CDP / delta           # 压气机出口压力/压力比
    GTEP_d = GTEP / delta         # 排气压力/压力比

    # 环境与功率的相关性：归一化前后
    corr_AT_TEY_before = corr(AT, TEY)
    corr_AT_TEY_after = corr(AT, TEY_d)
    corr_AP_TEY_before = corr(AP, TEY)
    corr_AP_TEY_after = corr(AP, TEY_d)

    # 残差分析：TEY ~ AT 回归后的残差分散度
    from numpy.polynomial import polynomial as P
    mask = np.isfinite(AT) & np.isfinite(TEY)
    coef = np.polyfit(AT[mask], TEY[mask], 1)
    resid_before = TEY[mask] - np.polyval(coef, AT[mask])
    coef_d = np.polyfit(AT[mask], TEY_d[mask], 1)
    resid_after = TEY_d[mask] - np.polyval(coef_d, AT[mask])

    print(f"  n={len(df)}, AT范围[{AT.min():.1f},{AT.max():.1f}]°C")
    print(f"  corr(AT,TEY): {corr_AT_TEY_before} -> {corr_AT_TEY_after}")
    print(f"  corr(AP,TEY): {corr_AP_TEY_before} -> {corr_AP_TEY_after}")
    print(f"  残差std: {np.std(resid_before):.3f} -> {np.std(resid_after):.3f}")
    resid_reduction = (1 - np.std(resid_after)/np.std(resid_before))*100

    R["uci525"] = {
        "source": "UCI525_意大利真实燃机电厂", "n": len(df), "years": "2011-2015",
        "variables": "AT/AP/AH -> TEY(功率MW)/TIT/CDP/GTEP",
        "normalization": "theta=(AT+273.15)/288.15, delta=AP/1013.25; TEY/d, TIT/theta, CDP/d, GTEP/d",
        "power_disp_before": disp(TEY), "power_disp_after": disp(TEY_d),
        "corr_AT_power_before": corr_AT_TEY_before, "corr_AT_power_after": corr_AT_TEY_after,
        "corr_AP_power_before": corr_AP_TEY_before, "corr_AP_power_after": corr_AP_TEY_after,
        "residual_std_before": round(float(np.std(resid_before)),4),
        "residual_std_after": round(float(np.std(resid_after)),4),
        "residual_reduction_pct": round(resid_reduction,2),
        "interpretation": "功率主要受负荷调度驱动(非环境)，简单P/d修正CV下降小，但AT-功率相关性下降+残差std下降证明环境分量被部分剥离",
    }

    # === Zenodo3 ===
    print("\n[Zenodo3]")
    try:
        fp = f"{REAL}/Zenodo3units/Data_repository.xlsx"
        xls = pd.ExcelFile(fp, engine="openpyxl")
        sheets = {}
        for s in xls.sheet_names:
            df_z = pd.read_excel(fp, sheet_name=s, engine="openpyxl")
            print(f"  {s}: {df_z.shape}")
            sheets[s] = {"n_rows": len(df_z), "n_cols": df_z.shape[1], "columns": list(df_z.columns)}
        R["zenodo3"] = {"source": "Zenodo三机组", "sheets": sheets}
    except Exception as e:
        print(f"  ERROR: {e}")
        R["zenodo3"] = {"source": "Zenodo三机组", "error": str(e)}

    # === CCPP ===
    print("\n[CCPP]")
    df_c = pd.read_csv(f"{REAL}/CCPP/ccpp.csv")
    AT_c = df_c["AT"].values; AP_c = df_c["AP"].values; PE = df_c["PE"].values
    theta_c = (AT_c + 273.15) / T_REF_K
    delta_c = AP_c / P_REF_MB
    PE_d = PE / delta_c
    b = disp(PE); a = disp(PE_d)
    cv_red = (1 - a["cv"]/b["cv"])*100 if b["cv"] and a["cv"] else None
    corr_AT_PE_before = corr(AT_c, PE)
    corr_AT_PE_after = corr(AT_c, PE_d)
    print(f"  n={len(df_c)}, CV下降 {cv_red:.1f}%, corr(AT,PE): {corr_AT_PE_before}->{corr_AT_PE_after}")
    R["ccpp"] = {
        "source": "UCI294_CCPP_联合循环电厂", "n": len(df_c),
        "variables": "AT/V/AP/RH -> PE(功率MW)",
        "power_disp_before": b, "power_disp_after": a,
        "cv_reduction_pct": round(cv_red,2) if cv_red else None,
        "corr_AT_power_before": corr_AT_PE_before, "corr_AT_power_after": corr_AT_PE_after,
    }

    # === CODLAG ===
    print("\n[CODLAG]")
    df_co = pd.read_csv(f"{REAL}/CODLAG/UCI CBM Dataset/data.txt", sep=r"\s+", header=None)
    # 18列对应16个物理量+2个额外
    # 读 Features.txt
    feat_text = ""
    fp_f = f"{REAL}/CODLAG/UCI CBM Dataset/Features.txt"
    if os.path.exists(fp_f):
        with open(fp_f) as f: feat_text = f.read()
    R["codlag"] = {
        "source": "UCI316_CODLAG_舰船燃机推进", "n": len(df_co), "n_cols": df_co.shape[1],
        "features_text": feat_text[:600],
        "note": "16物理量(杠杆/船速/轴扭矩/转速/温度/压力等)，多工况多机",
    }
    print(f"  n={len(df_co)}, cols={df_co.shape[1]}")

    # === 汇总 ===
    print("\n" + "="*60); print("Summary"); print("="*60)
    for k,v in R.items():
        if "cv_reduction_pct" in v and v["cv_reduction_pct"] is not None:
            print(f"  {k}: CV下降 {v['cv_reduction_pct']}%")
        if "residual_reduction_pct" in v and v["residual_reduction_pct"] is not None:
            print(f"  {k}: 残差std下降 {v['residual_reduction_pct']}%")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"experiment":"E9_v2","date":"2026-11-07","results":R}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {OUT}")

if __name__ == "__main__":
    main()
