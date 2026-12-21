#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round6_n1_waiter.py" "$S/t21_round6_selftest.py" && echo COMPILE_OK
echo "=== round6负例自测+容量算例 ==="; $PY "$S/t21_round6_selftest.py"
pkill -f 't21_round6_n1_waiter.py'; sleep 3
rmdir "$B/T21_noncross_round6_N1/.waiter_lock" 2>/dev/null
if ! ps aux | grep -v grep | grep -q t21_round6_n1_waiter; then
  nohup $PY "$S/t21_round6_n1_waiter.py" >/dev/null 2>&1 & echo "new_round6_pid=$!"
fi
sleep 5
echo "=== 唯一实例 ==="; ps aux | grep t21_round6_n1_waiter | grep -v grep | awk '{print $2}'
echo "=== SHA ==="; $PY -c "import hashlib;print('round6 SHA=',hashlib.sha256(open('$S/t21_round6_n1_waiter.py','rb').read()).hexdigest())"
echo "=== round6日志 ==="; tail -3 "$B/T21_noncross_round6_N1/logs/waiter.log"
echo "=== 4卡 ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 磁盘 ==="; $PY -c "import os;st=os.statvfs('/root/autodl-tmp');print(f'free={st.f_bavail*st.f_frsize/1024**3:.2f}GiB')"
echo ROUND6_FIX_DONE
