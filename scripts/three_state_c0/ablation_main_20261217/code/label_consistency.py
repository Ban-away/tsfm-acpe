# -*- coding: utf-8 -*-
"""t2: 新run npz 标签/机组索引与 E3 归档一致性核对（本地运行，需先取回新npz）。"""
import os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = sys.argv[1] if len(sys.argv) > 1 else "G1_film_branch"
G1 = os.path.abspath(os.path.join(HERE, "..", GROUP, "raw_scores"))
E3 = os.path.abspath(os.path.join(HERE, "..", "..", "E3_工况处理四臂"))
UNITS = [11, 14, 15, 20]

e3z = np.load(os.path.join(E3, "raw_scores_D_film_seed42.npz"))
e3_y = np.concatenate([e3z[f"labels_{u}"] for u in UNITS])
e3_n = {u: len(e3z[f"labels_{u}"]) for u in UNITS}

ok = True
for f in sorted(glob.glob(os.path.join(G1, "*.npz"))):
    z = np.load(f)
    y = z["y"]; units = z["units"]
    same_y = np.array_equal(y.astype(bool), e3_y.astype(bool))
    same_n = all(int((units == u).sum()) == e3_n[u] for u in UNITS)
    # ye/yl 与 y 的逻辑关系（晚段⊂全段；早段⊂全段）
    logic = bool((z["yl"] <= y).all() and (z["ye"] <= y).all())
    good = same_y and same_n and logic
    ok &= good
    print(os.path.basename(f), "labels_match_E3=", same_y, "unit_counts=", same_n, "label_logic=", logic)
print("LABEL_CONSISTENCY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
