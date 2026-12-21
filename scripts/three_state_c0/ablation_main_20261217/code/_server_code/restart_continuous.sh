#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_unified_scheduler.py" "$S/t25_t26_idle_waiter_v2.py" && echo COMPILE_OK
# 重启统一调度器（加载fix版30s轮询+边界修复,running p0_ncm子进程不受影响,lock+终态防重）
pkill -f 't21_unified_scheduler.py'
pkill -f 't25_t26_idle_waiter_v2.py'
sleep 3
rmdir "$B/.unified_scheduler_lock" "$B/.t25_t26_idle_lock_v2" 2>/dev/null
if ! ps aux | grep -v grep | grep -q 't21_unified_scheduler.py'; then
  nohup $PY "$S/t21_unified_scheduler.py" > "$B/unified_scheduler.log" 2>&1 &
  echo "new_unified_pid=$!"
fi
if ! ps aux | grep -v grep | grep -q 't25_t26_idle_waiter_v2.py'; then
  nohup $PY "$S/t25_t26_idle_waiter_v2.py" >/dev/null 2>&1 &
  echo "new_diag_waiter_pid=$!"
fi
sleep 5
echo "--- instances ---"; ps aux | grep -E 't21_unified_scheduler.py|t25_t26_idle_waiter_v2.py' | grep -v grep | grep -v _fix | awk '{print $2, $12}'
echo "--- SHA ---"; $PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t21_unified_scheduler.py','t25_t26_idle_waiter_v2.py']]"
echo "--- 4卡utilization ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- 在训p0_ncm未受影响 ---"; ps aux | grep p0_ncm.py | grep -- --tag | grep -v grep | wc -l
echo CONTINUOUS_RESTART_DONE
