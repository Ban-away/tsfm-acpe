# -*- coding: utf-8 -*-
"""P0-C 补充：UCI525跨文件晚段敏感性全表 + DS04/DS07更正标签CSV生成。"""
import os, sys, json, glob, importlib.util
import numpy as np
from sklearn.metrics import roc_auc_score
OUT = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_external_audit"
os.makedirs(OUT, exist_ok=True)
LR = "/root/autodl-tmp/logs_results"
spec = importlib.util.spec_from_file_location("g5", f"{LR}/g5_cpu_baselines/g5_cpu_baselines.py")
g5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g5)

# UCI525 逐文件晚段标签
groups, nf, nw, name = g5.LOADERS["uci525_noco"]()
agw = {}
for gn, (X, y, C) in groups.items():
    ws, ls, cs = g5.build_windows(X, y, C, "any")
    if ws: agw[gn] = (ws, ls, cs)
tr, va, te, sm = g5.make_split("uci525_noco", agw, 42)
y = np.array([it[1] for it in te])
yl_saved = g5.late_labels(y)
objg = {}
for gn in agw:
    for w in agw[gn][0]: objg[id(w)] = gn
gseq = [objg[id(it[0])] for it in te]
yl_g = np.zeros(len(y), bool)
for gn in dict.fromkeys(gseq):
    m = np.array([g == gn for g in gseq]); yl_g[m] = g5.late_labels(y[m])
rows = []
for p in sorted(glob.glob(f"{LR}/g5_cpu_baselines/uci525_noco_s*_*.npz")):
    b = os.path.basename(p)[:-4]
    parts = b.split("_"); s = int(parts[2][1:]); m = parts[3]
    z = np.load(p); sc = z["scores"]
    rows.append({"kind": "cpu_baseline", "method": m, "seed": s,
                 "auc_late_concat": float(roc_auc_score(yl_saved, sc)),
                 "auc_late_per_file": float(roc_auc_score(yl_g, sc))})
for s in [42, 123, 456]:
    z = np.load(f"{LR}/clean_uci525_noco_W60_EP300_full_s{s}_residuals.npz")
    sc = z["scores"]
    rows.append({"kind": "film", "method": "full_film", "seed": s,
                 "auc_late_concat": float(roc_auc_score(yl_saved, sc)),
                 "auc_late_per_file": float(roc_auc_score(yl_g, sc))})
for r in rows: r["diff"] = r["auc_late_per_file"] - r["auc_late_concat"]
json.dump({"cross_file_run": "windows[28:34] gt_2014.csv->gt_2015.csv", "late_diff_windows": int((yl_g != yl_saved).sum()),
           "note": "UCI525为同一连续序列按年分文件；拼接中点法1段跨文件边界。逐文件晚段为合规替代口径，差异≤0.01量级。",
           "sensitivity": rows}, open(f"{OUT}/uci525_late_sensitivity.json", "w"), indent=1, ensure_ascii=False)
print("uci525 sensitivity rows:", len(rows), "max|diff|:", max(abs(r["diff"]) for r in rows))

# DS04/DS07 更正标签CSV（由correction json生成；旧缓存只读不动）
CORR = "/root/autodl-tmp/code/runs/ablation_main_20261217/G5_cross_dataset/p0c_ds04_ds07_correction"
rep = json.load(open(f"{CORR}/ds04_ds07_correction.json"))
import pandas as pd
for ds in ["DS04", "DS07"]:
    v = rep[ds]
    cache = v["old_caches"]["/root/autodl-tmp/pilot/repo/runs/cache"]
    rows = []
    for u, v2 in v["units"].items():
        c = cache["rows"][u]
        first_row = c["cache_t_s_row"] - c["cache_t_s_local"]
        rows.append({"unit": int(u), "split": v2["split"],
                     "t_s_row_old_bug": c["cache_t_s_row"],
                     "t_s_row_v2": first_row + v2["onset_local_row_v2"],
                     "t_s_row_local_v2": v2["onset_local_row_v2"],
                     "t_s_cycle_true": v2["onset_cycle_v2"],
                     "t_s_official": v2["onset_cycle_v2"],
                     "onset_at_cycle_boundary": v2["onset_at_cycle_boundary"],
                     "all_healthy": v2["all_healthy"], "degraded_at_start": v2["degraded_at_start"],
                     "state_rollback": v2["state_rollback"], "within_cycle_flip": v2["within_cycle_flip"],
                     "label_version": "v2_hsrow_20261218"})
    pd.DataFrame(rows).to_csv(f"{CORR}/labels_{ds}_v2_corrected.csv", index=False)
    print(ds, "corrected labels CSV written,", len(rows), "units")
print("DONE")