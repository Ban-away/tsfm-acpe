#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
R3=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round3_DS02
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round3_scheduler.py" "$S/t21_round3_simtest.py" && echo COMPILE_OK
# 杀旧调度器（尚无训练,安全替换）
pkill -f 't21_round3_scheduler.py'
sleep 3
rmdir "$R3/.scheduler_lock" 2>/dev/null
echo "--- simtest ---"
$PY "$S/t21_round3_simtest.py"
# 单实例挂载新
if ! ps aux | grep -v grep | grep -q 't21_round3_scheduler.py'; then
  nohup $PY "$S/t21_round3_scheduler.py" > "$R3/logs/scheduler_v2.log" 2>&1 &
  echo "round3_v2_pid=$!"
fi
sleep 5
echo "--- single instance check ---"; ps aux | grep t21_round3_scheduler | grep -v grep | awk '{print $2}'
echo "--- v2 log ---"; tail -3 "$R3/logs/scheduler_v2.log"
echo ROUND3_V2_ARMED
