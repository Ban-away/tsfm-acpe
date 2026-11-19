import glob, json, numpy as np
from vus.metrics import get_metrics

prev = {}
try:
    prev = {d['file']: d['VUS_PR'] for d in json.load(open('logs_results/vus_pr_fixed99.json'))}
except Exception:
    pass

out = []
for p in sorted(glob.glob('logs_results/E3_工况处理四臂/raw_scores_*_fixed99.npz')):
    name = p.split('/')[-1]
    if name in prev:
        print({'file': name, 'VUS_PR': prev[name], 'cached': True}, flush=True)
        out.append({'file': name, 'n': 0, 'sw': 0, 'VUS_PR': prev[name], 'cached': True})
        continue
    d = np.load(p)
    s = np.concatenate([d[k] for k in d.files if k.startswith('scores_')])
    y = np.concatenate([d[k] for k in d.files if k.startswith('labels_')])
    sw = int(len(s) * 0.1)
    r = get_metrics(s, y, metric='VUS_PR', slidingWindow=sw)
    rec = {'file': name, 'n': int(len(s)), 'sw': sw, 'VUS_PR': float(r), 'cached': False}
    out.append(rec)
    print(rec, flush=True)

json.dump(out, open('logs_results/vus_pr_fixed99_v2.json', 'w'), indent=1)
print('DONE', len(out), flush=True)
