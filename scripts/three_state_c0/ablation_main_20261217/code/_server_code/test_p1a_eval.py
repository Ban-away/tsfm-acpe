# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, "/root/autodl-tmp/code/scripts/three_state_c0")
import numpy as np
import p1a_eval as E

rng = np.random.RandomState(0)
n = 1000
y = rng.rand(n) < 0.3
yl = y & (rng.rand(n) < 0.5)
scores = rng.rand(n) + y * 0.5
val = rng.rand(500)
units = np.repeat([11, 14, 15, 20], 250)
r = E.full_eval(scores, val, y, yl, units)
assert r["strict_greater"] and r["percentile_method"] == "linear"
assert r["confusion"]["TP"] + r["confusion"]["FN"] == int(y.sum())
assert 0 <= r["composite5"] <= 1
assert r["detection_1pct_fpr"]["fpr_budget"] == 0.01
assert len(r["per_unit"]) == 4
# NA case: all healthy
r2 = E.full_eval(scores, val, np.zeros(n, bool), np.zeros(n, bool), units)
assert r2["auc_full"] is None and r2["composite5"] is None
assert r2["confusion"]["n_pos"] == 0
# single-class late: all windows late -> late neg=0 -> auc_late None
r3 = E.full_eval(scores, val, y, np.ones(n, bool), units)
assert r3["auc_late"] is None
print("P1A_EVAL_SELFTEST_PASS", "composite=", round(r["composite5"], 4))
