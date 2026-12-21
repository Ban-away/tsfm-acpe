#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_unified_scheduler.py" "$S/t21_noproduct_selftest.py" && echo COMPILE_OK
echo "--- no_product正确判定自测 ---"; $PY "$S/t21_noproduct_selftest.py"
# 重启调度器加载修复（在训p0_ncm子进程不受影响,lock+终态+running_tags防重）
pkill -f 't21_unified_scheduler.py'
sleep 3
rmdir "$B/.unified_scheduler_lock" 2>/dev/null
if ! ps aux | grep -v grep | grep -q 't21_unified_scheduler.py'; then
  nohup $PY "$S/t21_unified_scheduler.py" > "$B/unified_scheduler.log" 2>&1 &
  echo "new_unified_pid=$!"
fi
sleep 5
echo "--- instance ---"; ps aux | grep t21_unified_scheduler.py | grep -v grep | grep -v _fix | awk '{print $2}'
echo "--- SHA ---"; $PY -c "import hashlib;print(hashlib.sha256(open('$S/t21_unified_scheduler.py','rb').read()).hexdigest())"
echo "--- 4卡 ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- 在训p0_ncm ---"; ps aux | grep p0_ncm.py | grep -- --tag | grep -v grep | wc -l
echo NOPRODUCT_FIX_RESTART_DONE
