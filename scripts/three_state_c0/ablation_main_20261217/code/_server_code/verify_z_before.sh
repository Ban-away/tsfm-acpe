#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_ds04_456_diag.py" "$S/t25_z_before_selftest.py" && echo COMPILE_OK
echo "--- z_before float32边界自测 ---"; $PY "$S/t25_z_before_selftest.py"
echo "--- approximate/actual grep ---"; grep -c "z_before_approximate\|z_actual_finite" "$S/t25_ds04_456_diag.py"
echo "--- SHA ---"; $PY -c "import hashlib;print('t25 SHA=',hashlib.sha256(open('$S/t25_ds04_456_diag.py','rb').read()).hexdigest())"
echo VERIFY_Z_BEFORE_DONE
