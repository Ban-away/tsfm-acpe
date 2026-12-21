#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
# 杀旧v2驻留等待器（磁盘更新无法改驻留逻辑→杀旧起新唯一实例）
pkill -f 't25_t26_idle_waiter_v2.py'
sleep 3
rmdir "$B/.t25_t26_idle_lock_v2" 2>/dev/null
if ! ps aux | grep -v grep | grep -q 't25_t26_idle_waiter_v2.py'; then
  nohup $PY "$S/t25_t26_idle_waiter_v2.py" >/dev/null 2>&1 &
  echo "new_waiter_v2_pid=$!"
fi
sleep 4
echo "--- single instance ---"; ps aux | grep t25_t26_idle_waiter_v2 | grep -v grep | awk '{print $2}'
echo "--- SHA ---"; $PY -c "import hashlib;print(hashlib.sha256(open('$S/t25_t26_idle_waiter_v2.py','rb').read()).hexdigest())"
echo "--- log ---"; tail -1 "$B/t25_t26_idle_waiter_v2.log"
echo "--- formal locks untouched ---"; ls "$B/T21_noncross_round1"/.lock_* 2>/dev/null | wc -l
echo V2_WAITER_REPLACED
