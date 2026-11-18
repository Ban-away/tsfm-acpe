import glob, json, numpy as np
from vus.metrics import get_metrics
out=[]
for p in sorted(glob.glob('logs_results/E3_工况处理四臂/raw_scores_*_fixed99.npz')):
    d=np.load(p)
    s=np.concatenate([d[k] for k in d.files if k.startswith('scores_')])
    y=np.concatenate([d[k] for k in d.files if k.startswith('labels_')])
    sw=int(len(s)*0.1)
    r=get_metrics(s,y,metric='VUS_PR',slidingWindow=sw)
    out.append({'file':p.split('/')[-1],'n':int(len(s)),'sw':sw,'VUS_PR':float(r)})
    print(out[-1], flush=True)
json.dump(out,open('logs_results/vus_pr_fixed99.json','w'),indent=1)
