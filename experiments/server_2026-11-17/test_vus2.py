# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, traceback

z = np.load("/root/autodl-tmp/logs_results/E3_工况处理四臂/raw_scores_D_film_seed42.npz")
sc = np.concatenate([z[k] for k in z.keys() if k.startswith("scores_")]).astype(float)
lb = np.concatenate([z[k] for k in z.keys() if k.startswith("labels_")]).astype(int)

from vus.metrics import get_metrics
try:
    r = get_metrics(sc, lb, metric="VUS-PR")
    print("VUS-PR =", r)
except Exception:
    tb = traceback.format_exc()
    print(tb)
