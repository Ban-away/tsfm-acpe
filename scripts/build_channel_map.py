# -*- coding: utf-8 -*-
"""生成三侧通道映射骨架 data/channel_map.json（手册步骤 0.7 / E01 任务）。

用法：python scripts/build_channel_map.py --ncmapss <DS02.h5> --cmapss <C-MAPSS目录>
        --petrobras <Petrobras_DataSet.csv> --out data/channel_map.json
生成后人工复核：所有 needs_review=true 的条目确认后改 false（E01 通道映射任务完成的定义）。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tsfm_acpe.data.channels import CMAPSS_KEEP, NCMAPSS_SENSOR_FAMILIES, PETROBRAS_PREFIXES, NCMAPSS_CMAPSS_HINTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncmapss", default=None)
    ap.add_argument("--cmapss", default=None)
    ap.add_argument("--petrobras", default=None)
    ap.add_argument("--out", default=os.path.join("data", "channel_map.json"))
    a = ap.parse_args()

    out = {"_doc": "三侧通道映射骨架；needs_review=true 项人工确认后置 false（E01 完成定义）",
           "ncmapss": {}, "cmapss": {}, "petrobras": {}, "hints": NCMAPSS_CMAPSS_HINTS}

    if a.ncmapss and os.path.exists(a.ncmapss):
        import h5py
        with h5py.File(a.ncmapss, "r") as f:
            tgt = [x.decode() for x in f["X_s_var"][:]]
            cov = [x.decode() for x in f["W_var"][:]]
        out["ncmapss"] = {"sensors": tgt, "flight_conditions": cov,
                          "families": NCMAPSS_SENSOR_FAMILIES, "needs_review": True}
    if a.cmapss and os.path.isdir(a.cmapss):
        out["cmapss"] = {"kept_14": CMAPSS_KEEP,
                         "excluded": ["s1", "s5", "s6", "s10", "s16", "s18", "s19"],
                         "ops": ["op1(alt类)", "op2(Mach类)", "op3(TRA类)"], "needs_review": True}
    if a.petrobras and os.path.exists(a.petrobras):
        import pandas as pd
        cols = list(pd.read_csv(a.petrobras, nrows=0).columns)
        sensors = [c for c in cols if c not in ("role", "offset_seconds")]
        fam = {}
        for c in sensors:
            pre = c.split("-")[0]
            fam.setdefault(pre, PETROBRAS_PREFIXES.get(pre, "未归类（复核）"))
        out["petrobras"] = {"n_sensors": len(sensors), "sensors": sensors,
                            "prefix_families": fam, "needs_review": True}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("写出:", a.out)


if __name__ == "__main__":
    main()
