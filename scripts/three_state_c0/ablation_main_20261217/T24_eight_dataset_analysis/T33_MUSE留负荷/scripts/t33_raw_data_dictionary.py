# -*- coding: utf-8 -*-
"""T33 MUSE原始数据字典核实（CPU只读）：五xlsx列定义/量纲/基准/负荷分组/健康行/TF组合/TE-CFTE负值。"""
import os, sys, io, json
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
M = r"D:\Development\paper\data\second\MUSE_重型燃机气路部件退化"
OUT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(OUT)
files = ["0-CF", "1-TF", "2-TE", "3-CFTF", "4-CFTE"]
report = {}
for nm in files:
    xl = pd.ExcelFile(os.path.join(M, nm + ".xlsx"))
    sheets = xl.sheet_names
    df = xl.parse(sheets[0])
    cols = list(df.columns)
    sig = ["σG,c", "ση,c", "σG,T", "ση,T"]
    sig_present = [c for c in sig if c in cols]
    healthy = int(((df[sig_present] == 1).all(axis=1)).sum()) if sig_present else None
    # load grouping
    pcol = "P" if "P" in cols else None
    loads = sorted(df[pcol].unique().tolist()) if pcol else None
    # response columns (non-sigma, non-P)
    resp = [c for c in cols if c not in sig_present and c != pcol]
    ranges = {c: [float(df[c].min()), float(df[c].max()), int((df[c] < 0).sum())] for c in resp}
    # TF unique sigma combos
    combos = df[sig_present].drop_duplicates().values.tolist() if sig_present else None
    report[nm] = {"sheets": sheets, "n_rows": len(df), "columns": cols,
                  "sigma_columns": sig_present, "response_columns": resp,
                  "response_ranges_min_max_nneg": ranges,
                  "load_column": pcol, "loads": loads,
                  "points_per_load": {str(int(L)): int((df[pcol] == L).sum()) for L in loads} if pcol else None,
                  "all_sigma_eq_1_healthy_rows": healthy,
                  "n_unique_sigma_combos": len(combos) if combos else None,
                  "sigma_combos_sample": combos[:6] if combos else None,
                  "has_delta_columns": any(c.startswith("Δ") for c in cols)}
# real
xr = pd.ExcelFile(os.path.join(M, "5-Real unit operating data.xlsx"))
rdf = xr.parse(xr.sheet_names[0], nrows=5)
report["5-Real"] = {"sheets": xr.sheet_names, "columns": list(rdf.columns), "head_sample": rdf.head(3).to_dict("records")}
json.dump(report, open(os.path.join(OUT, "t33_raw_data_dictionary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
for nm in files:
    r = report[nm]
    print(nm, "cols", r["columns"], "healthy_rows", r["all_sigma_eq_1_healthy_rows"], "sigma_combos", r["n_unique_sigma_combos"], "delta_cols", r["has_delta_columns"])
    print("   resp ranges(min,max,nneg):", r["response_ranges_min_max_nneg"])
print("Real cols:", report["5-Real"]["columns"])
print("DONE")