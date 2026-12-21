#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_t26_idle_waiter_v2.py" && echo COMPILE_OK
pkill -f 't25_t26_idle_waiter_v2.py'; sleep 3
rmdir "$B/.t25_t26_idle_lock_v2" 2>/dev/null
if ! ps aux | grep -v grep | grep -q t25_t26_idle_waiter_v2; then
  nohup $PY "$S/t25_t26_idle_waiter_v2.py" >/dev/null 2>&1 & echo "new_diag_pid=$!"
fi
sleep 50
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== 诊断日志 ==="; tail -5 "$B/t25_t26_idle_waiter_v2.log"
echo "=== 诊断进程 ==="; ps aux | grep -E 't25_ds04_456_diag|t26_g4_repr_diag' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "=== diag waiter SHA ==="; $PY -c "import hashlib;print(hashlib.sha256(open('$S/t25_t26_idle_waiter_v2.py','rb').read()).hexdigest()[:16])"
echo DIAG_FILL_DONE
