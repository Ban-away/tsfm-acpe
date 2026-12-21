#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/setup_round3.py" "$S/t21_round3_scheduler.py" && echo COMPILE_OK
$PY "$S/setup_round3.py"
R3=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round3_DS02
if ! ps aux | grep -v grep | grep -q t21_round3_scheduler; then
  nohup $PY "$S/t21_round3_scheduler.py" > "$R3/logs/scheduler.log" 2>&1 &
  echo "round3_scheduler_pid=$!"
fi
sleep 5
echo "--- round3 scheduler log ---"; tail -3 "$R3/logs/scheduler.log"
echo ROUND3_ARMED
