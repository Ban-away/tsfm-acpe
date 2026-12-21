#!/bin/bash
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_unit_holdout
PY=/root/miniconda3/bin/python
echo "=== schedule ==="; cat "$B/channel_recovery/schedule.log" 2>/dev/null
echo "=== recovery核验 ==="; $PY -c "
import json,glob,os
for f in sorted(glob.glob('$B/channel_recovery/*_recovery.json')):
    d=json.load(open(f))
    print(d['tag'],'bitwise=',d.get('reproduce_bitwise'),'allclose=',d.get('reproduce_allclose'),'maxdiff=',d.get('max_diff'),'status=',d.get('status','ok'))
"
echo "=== channel npz数 ==="; ls "$B/channel_recovery/"*_channel.npz 2>/dev/null | wc -l
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== recovery进程 ==="; ps aux | grep t19_channel_recovery | grep -v grep | wc -l
echo CHECK_RECOVERY_DONE
