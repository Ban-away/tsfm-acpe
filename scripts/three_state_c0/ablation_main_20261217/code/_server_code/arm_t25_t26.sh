#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
BASE=/root/autodl-tmp/code/runs/ablation_main_20261217
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t25_ds04_456_diag.py" "$S/t26_g4_repr_diag.py" "$S/t25_t26_idle_waiter.py" && echo COMPILE_OK
mkdir -p "$BASE/DS04_456_diag/logs" "$BASE/G4_repr_diag/logs"
if ! ps aux | grep -v grep | grep -q t25_t26_idle_waiter; then
  nohup $PY "$S/t25_t26_idle_waiter.py" >/dev/null 2>&1 &
  echo "idle_waiter_pid=$!"
fi
sleep 5
echo "--- waiter log ---"; tail -2 "$BASE/t25_t26_idle_waiter.log"
echo "--- formal queue status (round2 training) ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T25_T26_PREPARED
