# -*- coding: utf-8 -*-
"""T18试跑验收 v2(captain授权可回退2026-12-19):
修复:①文件锁+读旧合并写(避免并发覆盖,保留两组记录)②region_test_windows从config取③loss_curve缺失判FAIL不默认通过。"""
import json, os, sys, datetime, fcntl
import numpy as np
OUT="/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise"
EXPECT_REGION={"interp":1344,"extrap":2051}
TAGS=sys.argv[1:] or ["t18_interp_full_s42","t18_extrap_full_s42"]
SUM=f"{OUT}/summary/trial_check_t18.json"
os.makedirs(f"{OUT}/summary",exist_ok=True)
results={}
allok=True
for tag in TAGS:
    grp=tag.split("_")[1]
    pj=f"{OUT}/per_seed/{tag}.json"
    if not os.path.exists(pj):
        results[tag]={"status":"MISSING","all_ok":False}; allok=False; continue
    ps=json.load(open(pj))
    cfg=json.load(open(ps["config_path"])) if ps.get("config_path") and os.path.exists(ps["config_path"]) else {}
    z=np.load(ps["raw_score_path"])
    scores_finite=bool(np.isfinite(z["scores"]).all())
    region_sum=int(z["region"].sum()) if "region" in z.files else None
    lc=ps.get("loss_curve")
    has_lc=isinstance(lc,list) and len(lc)>0
    pd=cfg.get("pointwise_drop",{}) if isinstance(cfg.get("pointwise_drop"),dict) else {}
    checks={
        "converged": bool(ps.get("converged")),
        "holdout_match": ps.get("holdout")==grp,
        "region_test_count": cfg.get("region_test_windows")==EXPECT_REGION[grp],
        "npz_region_sum_match": region_sum==EXPECT_REGION[grp],
        "scores_finite": scores_finite,
        "loss_curve_present": has_lc,
        "loss_finite": bool(np.isfinite(np.array(lc)).all()) if has_lc else False,
        "no_divergence": (float(np.array(lc).max())<1e6) if has_lc else False,
        "pointwise_criterion": pd.get("pointwise_drop")==grp.upper() and pd.get("criterion")=="any_row_in_region",
    }
    ok=all(checks.values()); allok=allok and ok
    results[tag]={"checks":checks,"all_ok":ok,
        "region_test_windows_cfg":cfg.get("region_test_windows"),"expect":EXPECT_REGION[grp],
        "npz_region_sum":region_sum,"converged":ps.get("converged"),
        "n_dropped":pd.get("n_dropped"),"train_windows":cfg.get("train_windows"),
        "verified_at":datetime.datetime.now().isoformat()}
    print(tag,"ALL_OK" if ok else "FAIL",json.dumps({k:v for k,v in checks.items() if not v},ensure_ascii=False))
# 文件锁+读旧合并写,避免并发覆盖
with open(SUM,"a+") as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    f.seek(0); txt=f.read()
    try: old=json.loads(txt) if txt.strip() else {}
    except Exception: old={}
    oldtrials=old.get("trials",{})
    oldtrials.update(results)
    merged={"verified_at":datetime.datetime.now().isoformat(),
            "note":"v2合并写:保留各组记录;region从config;loss_curve缺失判FAIL",
            "trials":oldtrials}
    f.seek(0); f.truncate(); json.dump(merged,f,ensure_ascii=False,indent=1)
    fcntl.flock(f,fcntl.LOCK_UN)
print("TRIAL_CHECK_T18_DONE","PASS" if allok else "FAIL")
sys.exit(0 if allok else 1)
