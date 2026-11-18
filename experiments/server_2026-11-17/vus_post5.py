# vus_post5.py: 基于 vus_pr_fixed99_v4.json 缓存，仅补算 D_shuf s2024（18:17 才落盘）
# 输出 vus_pr_fixed99_v5.json（v4 全量 + 新增项）
import glob, json, os
import numpy as np
from vus.metrics import get_metrics

os.chdir('/root/autodl-tmp')

cache = {}
for d in json.load(open('logs_results/vus_pr_fixed99_v4.json')):
    cache[d['file']] = d['VUS_PR']
print('v4 cached:', len(cache), flush=True)

out = []
n_new = 0
for p in sorted(glob.glob('logs_results/E3_工况处理四臂/raw_scores_*_fixed99.npz')):
    name = os.path.basename(p)
    if name in cache:
        out.append({'file': name, 'VUS_PR': cache[name], 'cached': True})
        continue
    d = np.load(p)
    s = np.concatenate([d[k] for k in d.files if k.startswith('scores_')])
    y = np.concatenate([d[k] for k in d.files if k.startswith('labels_')])
    sw = int(len(s) * 0.1)
    v = float(get_metrics(s, y, metric='VUS_PR', slidingWindow=sw))
    out.append({'file': name, 'n': int(len(s)), 'sw': sw, 'VUS_PR': v, 'cached': False})
    n_new += 1
    print({'file': name, 'VUS_PR': round(v, 4)}, flush=True)

json.dump(out, open('logs_results/vus_pr_fixed99_v5.json', 'w'), indent=1)
print('DONE total=', len(out), 'new=', n_new, flush=True)
