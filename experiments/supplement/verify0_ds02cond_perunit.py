# -*- coding: utf-8 -*-
"""verify0_ds02cond_perunit.py — DS02 D 臂 (FiLM) s42: GLOBAL vs COND 逐机组归因 (纯本地 CPU 只读)

输入: 本地 F_混合工况专项/raw_scores_D_film_seed42{,_cond}.npz
输出: verify0_ds02cond_perunit.json (同目录) + 上传服务器 logs_results
口径: sklearn roc_auc_score 逐机组; 分位数做正常/故障分数分布对照。
红线: 单 seed 描述性证据, 不上升为机组级结论。
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = "."

def load(name):
    d = np.load(f"{HERE}/raw_scores_D_film_{name}.npz", allow_pickle=True)
    out = {}
    for u in (11, 14, 15, 20):
        out[u] = (d[f"scores_{u}"].astype(float), d[f"labels_{u}"].astype(bool))
    return out

def q(arr, p):
    return float(np.quantile(arr, p)) if len(arr) else None

g = load("seed42")
c = load("seed42_cond")

result = {"meta": {
    "what": "DS02 D_film seed42: cond-norm vs global per-unit comparison",
    "inputs": ["raw_scores_D_film_seed42.npz", "raw_scores_D_film_seed42_cond.npz"],
    "caveat": "single seed, descriptive only; not a unit-level conclusion",
    "date": "2026-11-12",
}, "units": {}, "pooled": {}}

# pooled AUC (all units, threshold-free)
gs = np.concatenate([g[u][0] for u in g]); gl = np.concatenate([g[u][1] for u in g])
cs = np.concatenate([c[u][0] for u in c]); cl = np.concatenate([c[u][1] for u in c])
result["pooled"] = {
    "auc_global": round(roc_auc_score(gl, gs), 4),
    "auc_cond": round(roc_auc_score(cl, cs), 4),
}

for u in sorted(g):
    gs_u, gl_u = g[u]; cs_u, cl_u = c[u]
    row = {
        "n": int(len(gs_u)), "n_pos": int(gl_u.sum()), "n_neg": int((~gl_u).sum()),
        "auc_global": round(roc_auc_score(gl_u, gs_u), 4),
        "auc_cond": round(roc_auc_score(cl_u, cs_u), 4),
        "global_norm": {"neg_P50": q(gs_u[~gl_u], .5), "neg_P90": q(gs_u[~gl_u], .9),
                        "neg_P99": q(gs_u[~gl_u], .99), "pos_P10": q(gs_u[gl_u], .1),
                        "pos_P50": q(gs_u[gl_u], .5)},
        "cond_norm": {"neg_P50": q(cs_u[~cl_u], .5), "neg_P90": q(cs_u[~cl_u], .9),
                      "neg_P99": q(cs_u[~cl_u], .99), "pos_P10": q(cs_u[cl_u], .1),
                      "pos_P50": q(cs_u[cl_u], .5)},
    }
    row["delta_auc"] = round(row["auc_cond"] - row["auc_global"], 4)
    # 正常窗 P90 混合/纯比值在这里不可用(无混合标记), 改报: 故障/正常分离度 (pos_P50 - neg_P99)
    row["sep_global"] = round(row["global_norm"]["pos_P10"] - row["global_norm"]["neg_P99"], 4)
    row["sep_cond"] = round(row["cond_norm"]["pos_P10"] - row["cond_norm"]["neg_P99"], 4)
    result["units"][str(u)] = row

# 等权 AUC (逐机组均权, 与 FD00x 口径一致)
aucs_g = [result["units"][str(u)]["auc_global"] for u in sorted(g)]
aucs_c = [result["units"][str(u)]["auc_cond"] for u in sorted(c)]
result["pooled"]["auc_eq_global"] = round(float(np.mean(aucs_g)), 4)
result["pooled"]["auc_eq_cond"] = round(float(np.mean(aucs_c)), 4)
result["pooled"]["delta_auc_eq"] = round(result["pooled"]["auc_eq_cond"] - result["pooled"]["auc_eq_global"], 4)

with open(f"{HERE}/verify0_ds02cond_perunit.json", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=1))
