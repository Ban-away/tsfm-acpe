#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round5_ds01_waiter.py" "$S/t21_round5_selftest.py" && echo COMPILE_OK
echo "--- R5修复自测 ---"; $PY "$S/t21_round5_selftest.py"
# 替换R5等待器（仅尚未发车R5,原N1/T19不动）
pkill -f 't21_round5_ds01_waiter.py'
sleep 3
rmdir "$B/T21_noncross_round5_DS01/.waiter_lock" 2>/dev/null
if ! ps aux | grep -v grep | grep -q 't21_round5_ds01_waiter.py'; then
  nohup $PY "$S/t21_round5_ds01_waiter.py" >/dev/null 2>&1 &
  echo "new_r5_waiter_pid=$!"
fi
sleep 4
echo "--- 唯一实例 ---"; ps aux | grep t21_round5_ds01_waiter | grep -v grep | awk '{print $2}'
echo "--- SHA ---"; $PY -c "import hashlib;print('R5 SHA=',hashlib.sha256(open('$S/t21_round5_ds01_waiter.py','rb').read()).hexdigest())"
echo "--- 原unified62297不动 ---"; ps aux | grep t21_unified_scheduler.py | grep -v grep | grep -v _fix | awk '{print $2}'
echo "--- 动态容量 ---"; $PY -c "import os;st=os.statvfs('/root/autodl-tmp');fb=st.f_bavail*st.f_frsize;print(f'free={fb/1024**3:.2f}GiB 剩8项需{(3.7+5.44+1.0):.2f}GiB 剩0项需{(5.44+1.0):.2f}GiB')"
echo R5_FIX_REPLACED
