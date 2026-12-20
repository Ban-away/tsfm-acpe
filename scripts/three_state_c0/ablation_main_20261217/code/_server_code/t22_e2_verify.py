# -*- coding: utf-8 -*-
"""E2历史24JSON只读核验：all_scores.max_P95.composite_5三种子均值，目标DS02 u15/16/18/20。
反向source→DS02（历史另一划分，不与t22正向拼作双向公平排名）。比对计划表期望值。"""
import json, os, glob
import numpy as np
E2 = r"方案与实验\实验结果\E2_跨失效模式迁移"
EXPECT_P95 = {"DS01": 0.8943, "DS03": 0.8427, "DS04": 0.8827, "DS05": 0.8821,
              "DS06": 0.8833, "DS07": 0.8888, "DS08a": 0.8314, "DS08c": 0.8732}
SEEDS = [42, 123, 456]
report = {}
all_p95 = []; all_p99 = []
for src, exp in EXPECT_P95.items():
    p95 = []; p99 = []; per_seed = {}
    for s in SEEDS:
        p = os.path.join(E2, f"e2_{src}_to_DS02_seed{s}.json")
        d = json.load(open(p, encoding="utf-8"))
        c95 = d["all_scores"]["max_P95"]["composite_5"]
        c99 = d["all_scores"]["max_P99"]["composite_5"]
        p95.append(c95); p99.append(c99); per_seed[str(s)] = {"P95": c95, "P99": c99}
    m95 = float(np.mean(p95)); m99 = float(np.mean(p99))
    all_p95 += p95; all_p99 += p99
    report[src] = {"per_seed": per_seed, "P95_mean": m95, "P99_mean": m99,
                   "expect_P95": exp, "P95_match": abs(m95 - exp) < 5e-4,
                   "test_units": d.get("test_units"), "train_ds": d.get("train_ds")}
    print(f"{src}: P95_mean={m95:.4f} expect={exp} match={abs(m95-exp)<5e-4} P99_mean={m99:.4f} test_units={d.get('test_units')}")
tot95 = float(np.mean(all_p95)); tot99 = float(np.mean(all_p99))
print(f"TOTAL P95_mean={tot95:.4f} (expect 0.8723) P99_mean={tot99:.4f} (expect 0.7918)")
print(f"DS08a seed123 P99={report['DS08a']['per_seed']['123']['P99']:.4f} (expect 0.7952)")
summary = {"per_source": report, "total_P95_mean": tot95, "total_P99_mean": tot99,
           "total_P95_match": abs(tot95 - 0.8723) < 5e-4, "total_P99_match": abs(tot99 - 0.7918) < 5e-4,
           "n_json": 24, "note": "历史E2反向source→DS02,max_P95.composite_5三种子均值,目标u15/16/18/20;另一划分不与t22正向拼双向排名"}
out = r"方案与实验\实验结果\主配置消融_20261217\T22_transfer\summary\e2_verification.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("E2_VERIFY_DONE ->", out)
