#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
B=/root/autodl-tmp/code/runs/ablation_main_20261217/T34_cnnae
PY=/root/miniconda3/bin/python
$PY -m py_compile "$S/t34_cnnae.py" "$S/setup_t34_cnnae.py" "$S/t34_dispatch.py" && echo COMPILE_OK
$PY "$S/setup_t34_cnnae.py"
if ! ps aux | grep -v grep | grep -q t34_dispatch; then
  nohup $PY "$S/t34_dispatch.py" > "$B/logs/dispatch_outer.log" 2>&1 &
  echo "t34_dispatch_pid=$!"
fi
sleep 90
echo "=== dispatch log ==="; tail -6 "$B/logs/dispatch.log" 2>/dev/null
echo "=== 首项DS01_s42 log ==="; tail -4 "$B/logs/t34_cnnae_DS01_s42.log" 2>/dev/null
echo "=== GPU ==="; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "=== t34_cnnae进程 ==="; ps aux | grep t34_cnnae.py | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo T34_LAUNCHED
