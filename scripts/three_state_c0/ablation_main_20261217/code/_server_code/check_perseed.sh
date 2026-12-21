#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
/root/miniconda3/bin/python -c "
import json
d=json.load(open('$B/per_seed/t17_loo_leave2_full_s42.json'))
print('per_seed thr/p99 keys:',[k for k in d if 'thr' in k.lower() or 'p99' in k.lower()])
print({k:d[k] for k in d if 'thr' in k.lower() or 'p99' in k.lower()})
print('all keys:',list(d.keys()))
"
echo CHECK_PERSEED_DONE
