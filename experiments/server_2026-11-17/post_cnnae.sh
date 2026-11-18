#!/bin/bash
LOG=/root/autodl-tmp/post_cnnae.log
echo "=== post-CNN-AE stats: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
while pgrep -f "cnn_ae_fair.py" > /dev/null || ! [ -f /root/autodl-tmp/logs_results/baseline_cnn_ae_fair_ncmapss.json ]; do sleep 120; done
$PY -c "
import json, numpy as np
from scipy import stats
fx = json.load(open('/root/autodl-tmp/logs_results/e3_fixed_rule_scores.json'))
fa = json.load(open('/root/autodl-tmp/logs_results/baseline_cnn_ae_fair_ncmapss.json'))
d = fx['D_film']['fixed_per_seed']
cnn = [fa['seeds'][s]['primary']['score'] for s in ['42','123','456']]
t1, p1 = stats.ttest_ind(d, cnn)
t2, p2 = stats.ttest_1samp(d, np.mean(cnn))
out = {'mainline_fixed': float(np.mean(d)), 'cnnae_fair_fixed': float(np.mean(cnn)), 'cnnae_fair_std': float(np.std(cnn)),
       'ttest_ind': {'t': round(float(t1),3), 'p': round(float(p1),4)},
       'ttest_1samp': {'t': round(float(t2),3), 'p': round(float(p2),4)}}
json.dump(out, open('/root/autodl-tmp/logs_results/mainline_vs_cnnae_fair.json','w'), indent=2)
print('mainline_fixed=%.4f vs cnn_ae_fair=%.4f: t=%.3f p=%.4f' % (np.mean(d), np.mean(cnn), t1, p1))
"
echo "=== post-CNN-AE DONE: $(date) ===" >> $LOG
