# -*- coding: utf-8 -*-
"""t8: 从复核 windows.csv 生成核定标签向量（TEST序），验证与G1/G6 npz窗序逐位对齐。
输出 corrected_labels.npz (y/yl/old/old_late/units/wt) + 对齐验证报告。"""
import os, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.abspath(os.path.join(HERE, "..", "..", "..", "04_实验结果汇总", "DS02_标签与基线复核_20261218"))
G1 = os.path.abspath(os.path.join(HERE, "..", "G1_film_branch", "raw_scores"))
OUT = os.path.abspath(os.path.join(HERE, "..", "G6_unseen_conditions", "label_correction"))
os.makedirs(OUT, exist_ok=True)

w = pd.read_csv(os.path.join(REV, "windows.csv"))
print("split values:", w["split"].unique())
te = w[w["split"] == "test"].copy()
UNITS = [11, 14, 15, 20]
te["uorder"] = te["unit"].map({u: i for i, u in enumerate(UNITS)})
te = te.sort_values(["uorder", "wt"]).reset_index(drop=True)
assert len(te) == 33692, len(te)
y = te["y"].to_numpy().astype(bool)
yl = te["late"].to_numpy().astype(bool)
old = te["old"].to_numpy().astype(bool)
old_late = te["old_late"].to_numpy().astype(bool)
units = te["unit"].to_numpy().astype(int)
wt = te["wt"].to_numpy().astype(int)

# 与 G1 npz 窗序逐位对齐验证
ref = np.load(os.path.join(G1, "g1_scale_s42.npz"))
assert np.array_equal(ref["units"], units), "units序不一致"
assert np.array_equal(ref["wt"], wt), "wt序不一致"
assert np.array_equal(ref["y"].astype(bool), old), "G1 npz y 应等于 old（历史标签）"
assert np.array_equal(ref["yl"].astype(bool), old_late), "G1 npz yl 应等于 old_late"
print("对齐验证PASS: G1 npz units/wt 与 windows.csv test 逐位一致；npz y/yl == old/old_late")
print(f"核定标签: y_sum={int(y.sum())} (old {int(old.sum())}), yl_sum={int(yl.sum())} (old_late {int(old_late.sum())})")
print(f"变化窗数: y {int((y != old).sum())}, yl {int((yl != old_late).sum())}")

# 区域分母核对（g6_label_check.csv）
gc = pd.read_csv(os.path.join(REV, "g6_label_check.csv"))
print(gc.to_string(index=False))

np.savez(os.path.join(OUT, "corrected_labels.npz"), y=y, yl=yl, old=old, old_late=old_late, units=units, wt=wt)
import shutil
shutil.copy(os.path.join(REV, "windows.csv"), os.path.join(OUT, "windows.csv"))
shutil.copy(os.path.join(REV, "g6_label_check.csv"), os.path.join(OUT, "g6_label_check.csv"))
json.dump({"source": "DS02_标签与基线复核_20261218/windows.csv", "alignment_verified_against": "g1_scale_s42.npz",
           "y_sum": int(y.sum()), "yl_sum": int(yl.sum()), "old_sum": int(old.sum()), "old_late_sum": int(old_late.sum()),
           "changed_y": int((y != old).sum()), "changed_yl": int((yl != old_late).sum())},
          open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
print("saved:", OUT)
