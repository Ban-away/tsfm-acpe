#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/p1a_cnnae.py" "$S/t21_noncross_runner.py" "$S/t19_runner.py" "$S/t21_noncross_scheduler.py" && echo COMPILE_OK
if ! ps aux | grep -v grep | grep -q 't21_noncross_scheduler.py'; then
  nohup $PY "$S/t21_noncross_scheduler.py" > /root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1/logs/scheduler.log 2>&1 &
  echo "scheduler_pid=$!"
fi
sleep 5
echo "--- scheduler log ---"; tail -3 /root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1/logs/scheduler.log
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo SCHEDULER_ARMED
