#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
BASE=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_unified_scheduler.py" && echo COMPILE_OK
# 杀round3旧守候器PID39301（尚无训练,安全替换为统一调度器）
pkill -f 't21_round3_scheduler.py'
sleep 3
rmdir "$BASE/T21_noncross_round3_DS02/.scheduler_lock" 2>/dev/null
# 单实例挂载统一调度器
if ! ps aux | grep -v grep | grep -q 't21_unified_scheduler.py'; then
  nohup $PY "$S/t21_unified_scheduler.py" > "$BASE/unified_scheduler.log" 2>&1 &
  echo "unified_pid=$!"
fi
sleep 5
echo "--- single instance ---"; ps aux | grep -E 't21_unified_scheduler|t21_round3_scheduler' | grep -v grep | awk '{print $2, $12, $13}'
echo "--- unified log ---"; tail -3 "$BASE/unified_scheduler.log"
echo "--- DS04 s456 FAILED preserve ---"; ls "$BASE/T21_noncross_round2/per_seed/"*s456*.FAILED.json 2>/dev/null
echo UNIFIED_ARMED
