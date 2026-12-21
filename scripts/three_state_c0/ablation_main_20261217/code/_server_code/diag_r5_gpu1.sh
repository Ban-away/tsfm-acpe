#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== round5等待器日志尾 ==="; tail -6 "$B/T21_noncross_round5_DS01/logs/waiter.log" 2>/dev/null
echo "=== round5等待器存活 ==="; ps aux | grep t21_round5_ds01_waiter | grep -v grep | awk '{print $2}'
echo "=== T19在训t19_runner ==="; ps aux | grep t19_runner.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== T19清单终态 ==="; /root/miniconda3/bin/python -c "
import json,os
d='$B/T19_unit_holdout'
tags=json.load(open(d+'/first42_expected.json'))['tags']
for t in tags:
    term=os.path.exists(d+'/per_seed/'+t+'.json') or os.path.exists(d+'/per_seed/'+t+'.FAILED.json')
    print(' ',t,'terminal=',term)
"
echo "=== 磁盘字节 ==="; /root/miniconda3/bin/python -c "import os;st=os.statvfs('/root/autodl-tmp');print(f'free={st.f_bavail*st.f_frsize/1024**3:.2f}GiB')"
echo DIAG_R5_GPU1_DONE
