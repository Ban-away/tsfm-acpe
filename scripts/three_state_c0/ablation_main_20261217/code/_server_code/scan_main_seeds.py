# -*- coding: utf-8 -*-
"""定位主配置 full/noFiLM/noVAE 的5种子归档（p0_unified_* 与 chronos_universal_*）。"""
import json, glob, os
RES = "/root/autodl-tmp/code/runs/full_validation"
pats = ["p0_unified_*.json", "chronos_universal_val*.json", "ablation_multiseed*.json"]
seen = set()
for pat in pats:
    for f in sorted(glob.glob(f"{RES}/{pat}")):
        if f in seen:
            continue
        seen.add(f)
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for exp, r in d.items():
            if not isinstance(r, dict) or "config" not in r:
                continue
            cfg = r["config"]
            if cfg.get("dataset", "DS02") != "DS02":
                continue
            m = r.get("all_score_results", {}).get("max_P99", {})
            if not m:
                continue
            print(f"{os.path.basename(f)} | {exp} | seed={cfg.get('seed')} EP={cfg.get('EP')} "
                  f"film={cfg.get('use_film')} novae={cfg.get('no_vae')} concat={cfg.get('concat')} "
                  f"headclip={cfg.get('head_clip')} auc_l={m.get('auc_late'):.4f} "
                  f"paper5={m.get('paper5')} paper5_full={m.get('paper5_full')} "
                  f"npz={os.path.exists(f.replace('.json', '.npz'))}")
