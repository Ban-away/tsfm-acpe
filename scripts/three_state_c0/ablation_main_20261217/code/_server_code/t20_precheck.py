# -*- coding: utf-8 -*-
"""T20 MUSE预检（CPU）：5仿真稳态网格负荷/退化强度grid+传感范围+单位+通道物理对齐DS02评估。
离散网格不拼滑窗;真实时序无起点只报稳定性。P1-A冻结模型跨域物理响应探针。"""
import os, json
import pandas as pd
import numpy as np
D = "/root/autodl-tmp/data/MUSE_HeavyGT_GasPath"
SIM = ["0-CF", "1-TF", "2-TE", "3-CFTF", "4-CFTE"]
DS02_SENSORS = ['T24','T30','T48','T50','P15','P2','P21','P24','Ps30','P40','P50','Nf','Nc','Wf']
report = {"simulation": {}, "channel_alignment_proposal": {}, "notes": []}
for name in SIM:
    df = pd.read_excel(f"{D}/{name}.xlsx")
    cols = list(df.columns)
    resp = [c for c in cols if c in ["P2", "T2", "T3", "T4", "ΔP2", "ΔT2", "ΔT3", "ΔT4"]]
    deg = [c for c in cols if c.startswith("σ")]
    rec = {"n_rows": int(len(df)), "columns": cols, "load_P_range": [float(df["P"].min()), float(df["P"].max())],
           "load_P_unique": int(df["P"].nunique()), "deg_params": deg,
           "deg_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in deg},
           "response_cols": resp, "response_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in resp}}
    report["simulation"][name] = rec
    print(f"{name}: rows={len(df)} load_P_unique={rec['load_P_unique']} deg={deg} resp={resp}")
# 真实时序
real = pd.read_excel(f"{D}/5-Real unit operating data.xlsx")
report["real"] = {"n_rows": int(len(real)), "columns": list(real.columns),
                  "date_range": [str(real["Date"].min()), str(real["Date"].max())],
                  "P_range": [float(real["P"].min()), float(real["P"].max())]}
print(f"real: rows={len(real)} date {report['real']['date_range']}")
# 通道物理对齐提案（MUSE地面燃机P2/T2/T3/T4 → DS02航空14通道,近似稳态站点对齐,须用户核定）
report["channel_alignment_proposal"] = {
    "MUSE_P2": "DS02 P2 (压气机进口压力,站点2)",
    "MUSE_T2": "DS02 T24 (站点2温度,航空T24≈地面T2,待核)",
    "MUSE_T3": "DS02 T30 (燃烧室出口/涡轮进口温度,站点3,待核)",
    "MUSE_T4": "DS02 T48 (涡轮出口温度,站点4,待核)",
    "unmapped_DS02_channels": "其余10通道(T50/P15/P21/P24/PS30/P40/P50/Nf/Nc/Wf)MUSE无对应→填健康基线或0,跨域探针不确定性须注明",
    "unit_caution": "MUSE T℃/P Kpa vs DS02 T°R/P psia,单位换算须核;冻结模型标准化用DS02 mx/sx,跨域输入须同单位换算后标准化"}
report["notes"] = ["离散稳态网格(280行=负荷×退化强度),不拼滑窗;每稳态点复制60采样构窗供冻结模型重构",
                   "同负荷点残差方向/强度排序:固定P比较CF/TF/TE/CFTF/CFTE残差",
                   "真实时序516000行无故障起点,只报稳定性(残差漂移/波动),不报检出延迟",
                   "通道对齐为近似提案,跨域物理响应非独立盲测,结论限受控仿真+真实背景稳定性",
                   "单位换算+10通道填充策略属协议须用户核定后GPU推理"]
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t20_precheck.json", "w"), ensure_ascii=False, indent=1)
print("T20_PRECHECK_DONE")
