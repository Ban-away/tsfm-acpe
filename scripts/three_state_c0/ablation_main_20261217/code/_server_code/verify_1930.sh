#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py" "$S/t25_t26_rng_replay_selftest.py" && echo COMPILE_OK
echo "--- CPU跨轮RNG回放自测 ---"; $PY "$S/t25_t26_rng_replay_selftest.py"
echo "--- z真实值hook grep ---"; grep -c "z_before_absmax\|z_after_absmax\|register_forward_hook" "$S/t25_ds04_456_diag.py"
echo "--- 完整RNG grep ---"; grep -c "np_rng_full\|py_rng_full" "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py"
echo "--- 残留部分RNG(应为0) ---"; grep -c "get_state()\[1\]\|getstate()\[1\]" "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py"
echo "--- SHA ---"; $PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t25_ds04_456_diag.py','t26_g4_repr_diag.py']]"
echo VERIFY_1930_DONE
