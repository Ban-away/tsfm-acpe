#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py" "$S/t25_t26_idle_waiter_v2.py" "$S/t25_t26_selftest.py" && echo COMPILE_OK
echo "--- script SHA ---"
$PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t25_ds04_456_diag.py','t26_g4_repr_diag.py','t25_t26_idle_waiter_v2.py']]"
echo "--- selftest ---"
$PY "$S/t25_t26_selftest.py"
