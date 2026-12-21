#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round5_ds01_waiter.py" "$S/setup_round6_n1.py" "$S/t21_round6_n1_waiter.py" "$S/t25_t26_idle_waiter_v2.py" "$S/t19_channel_audit.py" "$S/t25_t26_selftest_v3.py" && echo COMPILE_OK
echo "=== round6 setup ==="; $PY "$S/setup_round6_n1.py"
echo "=== T19通道核查 ==="; $PY "$S/t19_channel_audit.py" 2>&1 | tail -12
echo "=== 诊断负例自测v3 ==="; $PY "$S/t25_t26_selftest_v3.py" 2>&1 | tail -4
# 挂round6等待器
if ! ps aux | grep -v grep | grep -q t21_round6_n1_waiter; then
  nohup $PY "$S/t21_round6_n1_waiter.py" >/dev/null 2>&1 & echo "round6_waiter_pid=$!"
fi
# 替换round5等待器（容量修复）
pkill -f 't21_round5_ds01_waiter.py'; sleep 2
rmdir "$B/T21_noncross_round5_DS01/.waiter_lock" 2>/dev/null
if ! ps aux | grep -v grep | grep -q t21_round5_ds01_waiter; then
  nohup $PY "$S/t21_round5_ds01_waiter.py" >/dev/null 2>&1 & echo "new_r5_pid=$!"
fi
# 替换诊断等待器（01:45修复）
pkill -f 't25_t26_idle_waiter_v2.py'; sleep 2
rmdir "$B/.t25_t26_idle_lock_v2" 2>/dev/null
if ! ps aux | grep -v grep | grep -q t25_t26_idle_waiter_v2; then
  nohup $PY "$S/t25_t26_idle_waiter_v2.py" >/dev/null 2>&1 & echo "new_diag_pid=$!"
fi
sleep 4
echo "=== 实例 ==="; ps aux | grep -E 't21_round6_n1_waiter|t21_round5_ds01_waiter|t25_t26_idle_waiter_v2|t21_unified_scheduler.py' | grep -v grep | grep -v _fix | awk '{print $2, $12}'
echo "=== SHA ==="; $PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t21_round5_ds01_waiter.py','t21_round6_n1_waiter.py','t25_t26_idle_waiter_v2.py']]"
echo ARM_0145_DONE
