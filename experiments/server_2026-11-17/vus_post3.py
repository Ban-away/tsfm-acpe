# vus_post3.py: 只为 D_shuf / D_const 新落盘 npz 补算 VUS-PR，复用 v1/v2 缓存
import glob, json, os
import numpy as np
from vus.metrics import get_metrics

os.chdir('/root/autodl-tmp')
cache = {}
for f in ['logs_results/vus_pr_fixed99_v2.json', 'logs_results/vus_pr_fixed99.json']:
    try:
        for d in json.load(open(f)):
            cache.setdefault(d['file'], d['VUS_PR'])
    except Exception:
        pass

out = []
for p in sorted(glob.glob('logs_results/E3_工况处理四臂/raw_scores_*_fixed99.npz')):
    name = os.path.basename(p)
    if not (name.startswith('raw_scores_D_shuf') or name.startswith('raw_scores_D_const')):
        if name in cache:
            out.append({'file': name, 'VUS_PR': cache[name], 'cached': True})
        continue
    d = np.load(p)
    s = np.concatenate([d[k] for k in d.files if k.startswith('scores_')])
    y = np.concatenate([d[k] for k in d.files if k.startswith('labels_')])
    sw = int(len(s) * 0.1)
    v = float(get_metrics(s, y, metric='VUS_PR', slidingWindow=sw))
    out.append({'file': name, 'n': int(len(s)), 'sw': sw, 'VUS_PR': v, 'cached': False})
    print({'file': name, 'VUS_PR': round(v, 4)}, flush=True)

json.dump(out, open('logs_results/vus_pr_fixed99_v3.json', 'w'), indent=1)
print('DONE', len(out), flush=True)
