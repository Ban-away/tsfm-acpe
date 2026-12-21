#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T17_loo
PY=/root/miniconda3/bin/python
echo "=== T17完成数（主json收敛,排除派生）==="; $PY -c "
import json,glob,os
ok=[];fail=[]
for f in glob.glob('$B/per_seed/*.json'):
    bn=os.path.basename(f)
    if 'FAILED' in bn or 'p1a_eval' in bn or 'outer_exit' in bn: continue
    d=json.load(open(f))
    if d.get('converged'): ok.append(bn.replace('.json',''))
for f in glob.glob('$B/per_seed/*.FAILED.json'): fail.append(os.path.basename(f))
print('收敛=',len(ok),'FAILED=',len(fail))
print('ok:',sorted(ok))
"
echo "=== T17在训进程 ==="; ps aux | grep t17_loo_runner.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== schedule尾 ==="; tail -4 "$B/logs/schedule.log"
echo CHECK_T17_DONE
