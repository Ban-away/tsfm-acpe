#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py" "$S/t26_cpu_dryrun.py" && echo COMPILE_OK
echo "--- T26 CPU干跑 ---"; $PY "$S/t26_cpu_dryrun.py" 2>&1 | tail -8
echo "--- 等待器服务器侧两负向自测 ---"; $PY "$S/t25_t26_selftest_v2.py" 2>&1 | grep -E "zero_byte|no_outer_no_anomaly|ALL_PASS|HAS_FAIL"
echo "--- SHA ---"; $PY -c "import hashlib;[print(f,hashlib.sha256(open('$S/'+f,'rb').read()).hexdigest()[:16]) for f in ['t25_ds04_456_diag.py','t26_g4_repr_diag.py','t25_t26_idle_waiter_v2.py']]"
echo "--- 磁盘两臂峰值预检 ---"; df -BG /root/autodl-tmp | tail -1
echo "--- ckpt固定路径grep ---"; grep -c "os.replace(_tmp, last_ckpt)" "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py"
echo "--- 等待器实例 ---"; ps aux | grep t25_t26_idle_waiter_v2 | grep -v grep | awk '{print $2}'
echo VERIFY_1925_DONE
