#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t21_round5_ds01_waiter.py" && echo COMPILE_OK
pkill -f 't21_round5_ds01_waiter.py'; sleep 3
rmdir "$B/T21_noncross_round5_DS01/.waiter_lock" 2>/dev/null
if ! ps aux | grep -v grep | grep -q t21_round5_ds01_waiter; then
  nohup $PY "$S/t21_round5_ds01_waiter.py" >/dev/null 2>&1 & echo "new_r5_pid=$!"
fi
sleep 40
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== round5日志尾 ==="; tail -4 "$B/T21_noncross_round5_DS01/logs/waiter.log"
echo "=== DS01在训 ==="; ps aux | grep -E 'p0_ncm.py.*DS01|t21_noncross_runner.py.*DS01' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "=== SHA ==="; $PY -c "import hashlib;print('R5 SHA=',hashlib.sha256(open('$S/t21_round5_ds01_waiter.py','rb').read()).hexdigest()[:16])"
echo R5_GPU1_RESTART_DONE
