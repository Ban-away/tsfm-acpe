#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/setup_round5_ds01.py" "$S/t21_round5_ds01_waiter.py" "$S/t25_t26_idle_waiter_v2.py" && echo COMPILE_OK
$PY "$S/setup_round5_ds01.py"
# 挂DS01 round5等待器
if ! ps aux | grep -v grep | grep -q t21_round5_ds01_waiter; then
  nohup $PY "$S/t21_round5_ds01_waiter.py" >/dev/null 2>&1 &
  echo "ds01_waiter_pid=$!"
fi
# 替换诊断等待器加载round5识别
pkill -f 't25_t26_idle_waiter_v2.py'
sleep 3
rmdir "$B/.t25_t26_idle_lock_v2" 2>/dev/null
if ! ps aux | grep -v grep | grep -q 't25_t26_idle_waiter_v2.py'; then
  nohup $PY "$S/t25_t26_idle_waiter_v2.py" >/dev/null 2>&1 &
  echo "new_diag_waiter_pid=$!"
fi
sleep 4
echo "--- instances ---"; ps aux | grep -E 't21_round5_ds01_waiter|t25_t26_idle_waiter_v2|t21_unified_scheduler.py' | grep -v grep | grep -v _fix | awk '{print $2, $12}'
echo "--- 字节门控 ---"; $PY -c "import os;st=os.statvfs('/root/autodl-tmp');fb=st.f_bavail*st.f_frsize;print(f'free={fb}B={fb/1024**3:.2f}GiB DS01+diag+safety需{(3.7+2.8+1.0):.1f}GiB')"
echo "--- round5许可 ---"; ls "$B/T21_noncross_round5_DS01/CODEX_RELEASED" "$B/T21_noncross_round5_DS01/first42_expected.json"
echo "--- SHA ---"; $PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t21_round5_ds01_waiter.py','t25_t26_idle_waiter_v2.py']]"
echo ROUND5_ARMED
