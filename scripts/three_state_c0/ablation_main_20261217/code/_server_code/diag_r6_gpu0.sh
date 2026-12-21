#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== round6等待器PID ==="; ps aux | grep t21_round6_n1_waiter | grep -v grep | awk '{print $2}'
echo "=== round6日志尾 ==="; tail -8 "$B/T21_noncross_round6_N1/logs/waiter.log"
echo "=== round6在训p0_ncm ==="; ps aux | grep p0_ncm.py | grep -- --tag | grep -v grep | awk '{print $2, $16, $17, $18, $19, $20}'
echo "=== round6终态 ==="; /root/miniconda3/bin/python -c "
import json,os,glob
d='$B/T21_noncross_round6_N1'
ok=len([f for f in glob.glob(d+'/per_seed/*.json') if 'FAILED' not in f and 'p1a_eval' not in f])
fail=len(glob.glob(d+'/per_seed/*.FAILED.json'))
print('converged=',ok,'FAILED=',fail)
for f in glob.glob(d+'/per_seed/*.FAILED.json'): print('  FAIL',os.path.basename(f))
"
echo "=== 磁盘 ==="; /root/miniconda3/bin/python -c "import os;st=os.statvfs('/root/autodl-tmp');print(f'free={st.f_bavail*st.f_frsize/1024**3:.2f}GiB')"
echo DIAG_R6_GPU0_DONE
