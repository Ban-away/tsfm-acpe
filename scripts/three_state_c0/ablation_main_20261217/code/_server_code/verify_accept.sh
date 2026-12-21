#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_t26_idle_waiter_v2.py" "$S/t25_t26_acceptance_selftest.py" && echo COMPILE_OK
echo "=== 诊断验收负例自测+获准tag核对 ==="; $PY "$S/t25_t26_acceptance_selftest.py"
echo "=== diag waiter SHA ==="; $PY -c "import hashlib;print(hashlib.sha256(open('$S/t25_t26_idle_waiter_v2.py','rb').read()).hexdigest())"
echo "=== diag waiter PID81047不重启 ==="; ps aux | grep t25_t26_idle_waiter_v2 | grep -v grep | awk '{print $2}'
echo VERIFY_ACCEPT_DONE
