#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_t26_idle_waiter_v2.py" "$S/t25_t26_offline_selftest.py" && echo COMPILE_OK
echo "=== 离线负例验证 ==="; $PY "$S/t25_t26_offline_selftest.py"
echo "=== diag waiter SHA ==="; $PY -c "import hashlib;print(hashlib.sha256(open('$S/t25_t26_idle_waiter_v2.py','rb').read()).hexdigest())"
echo "=== 诊断等待器进程（应空,严禁重启）==="; ps aux | grep t25_t26_idle_waiter_v2 | grep -v grep | wc -l
echo "=== T17在训不动 ==="; ps aux | grep t17_loo_runner.py | grep -v grep | wc -l
echo VERIFY_OFFLINE_DONE
