# -*- coding: utf-8 -*-
"""T20 MUSE数据清点登记（CPU只读）：6工作簿结构/时间戳/机组号/负荷/健康参照/采样连续性，真实vs仿真分开。"""
import os, json
import pandas as pd
D = "/root/autodl-tmp/data/MUSE_HeavyGT_GasPath"
report = {}
for fn in sorted(os.listdir(D)):
    if not fn.endswith(".xlsx"):
        continue
    p = os.path.join(D, fn)
    try:
        xl = pd.ExcelFile(p)
        sheets = {}
        for sh in xl.sheet_names:
            df = xl.parse(sh, nrows=5)
            full = xl.parse(sh)
            sheets[sh] = {"n_rows": int(len(full)), "columns": list(full.columns)[:20],
                          "head_sample": df.head(2).to_dict("records")}
        report[fn] = {"size_bytes": os.path.getsize(p), "sheets": sheets,
                      "type": "real" if "Real" in fn else "simulation"}
    except Exception as e:
        report[fn] = {"error": str(e)}
    print(fn, "type=", report[fn].get("type"), "sheets=", list(report[fn].get("sheets", {}).keys()))
json.dump(report, open("/root/autodl-tmp/code/runs/ablation_main_20261217/t20_muse_inventory.json", "w"),
          ensure_ascii=False, indent=1, default=str)
print("T20_MUSE_INVENTORY_DONE")
