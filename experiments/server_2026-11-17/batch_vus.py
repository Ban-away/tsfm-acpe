# -*- coding: utf-8 -*-
import numpy as np, json, glob, os, sys
sys.stdout.reconfigure(encoding='utf-8')
from vus.metrics import get_metrics

E3 = "/root/autodl-tmp/logs_results/E3_工况处理四臂"
results = {}
for fp in sorted(glob.glob(f"{E3}/raw_scores_*.npz")):
    name = os.path.basename(fp).replace("raw_scores_", "").replace(".npz", "")
    z = np.load(fp)
    sc = np.concatenate([z[k] for k in z.keys() if k.startswith("scores_")]).astype(float)
    lb = np.concatenate([z[k] for k in z.keys() if k.startswith("labels_")]).astype(int)
    try:
        r = get_metrics(sc, lb, metric='vus', slidingWindow=60)
        results[name] = {"VUS_ROC": round(float(r["VUS_ROC"]), 4), "VUS_PR": round(float(r["VUS_PR"]), 4)}
        print(name, results[name], flush=True)
    except Exception as ex:
        results[name] = {"error": str(ex)[:100]}
        print(name, "FAILED", str(ex)[:80], flush=True)
    # 回填对应e3 JSON
    arm, seed = name.rsplit("_seed", 1)
    jp = f"{E3}/e3_{arm}_seed{seed}.json"
    if os.path.exists(jp):
        d = json.load(open(jp))
        d["vus_pr"] = results[name].get("VUS_PR")
        d["vus_roc"] = results[name].get("VUS_ROC")
        d["vus_note"] = "v14.7修复计算：get_metrics(metric='vus', slidingWindow=60)——原调用漏slidingWindow且metric串'VUS-PR'非法"
        json.dump(d, open(jp, "w"), indent=2, ensure_ascii=False, default=str)
json.dump(results, open(f"{E3}/vus_pr_results_v147.json", "w"), indent=2)
print("SAVED vus_pr_results_v147.json")
