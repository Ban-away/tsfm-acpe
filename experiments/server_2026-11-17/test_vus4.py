# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, time, traceback

z = np.load("/root/autodl-tmp/logs_results/E3_工况处理四臂/raw_scores_D_film_seed42.npz")
sc = np.concatenate([z[k] for k in z.keys() if k.startswith("scores_")]).astype(float)
lb = np.concatenate([z[k] for k in z.keys() if k.startswith("labels_")]).astype(int)

from vus.metrics import get_metrics
t0 = time.time()
try:
    r = get_metrics(sc, lb, metric='vus', slidingWindow=60)
    print(f"VUS_ROC={r['VUS_ROC']}, VUS_PR={r['VUS_PR']} （耗时{time.time()-t0:.1f}s）")
except Exception:
    print(traceback.format_exc()[-800:])
