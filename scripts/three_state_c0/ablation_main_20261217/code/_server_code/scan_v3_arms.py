# -*- coding: utf-8 -*-
"""扫描 v3 统一协议归档：列出各文件的实验臂/种子/关键指标，定位 full/noFiLM/ID 五种子。"""
import json, glob, os
RES = "/root/autodl-tmp/code/runs/full_validation"
for f in sorted(glob.glob(f"{RES}/ablation_unified_v3*.json")):
    try:
        d = json.load(open(f))
    except Exception as e:
        print(os.path.basename(f), "LOAD_ERR", e); continue
    for exp, r in d.items():
        if not isinstance(r, dict) or "config" not in r:
            continue
        cfg = r["config"]
        m = r.get("all_scores", {}).get("max_P99", r.get("best_metrics", {}))
        print(f"{os.path.basename(f)} | {exp} | seed={cfg.get('seed')} EP={cfg.get('EP')} "
              f"film={r.get('use_film')} vae={r.get('use_vae')} in={r.get('enable_in')} "
              f"auc_l={m.get('auc_late')} paper5={m.get('paper5', 'NA')} paper5_full={m.get('paper5_full', 'NA')} "
              f"pr_auc={'pr_auc' in m}")
