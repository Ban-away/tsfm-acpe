#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
$S/../../../miniconda3/bin/python -m py_compile "$S/t21_runner.py" "$S/t19_runner.py" 2>/dev/null || /root/miniconda3/bin/python -m py_compile "$S/t21_runner.py" "$S/t19_runner.py"
echo "COMPILE_EXIT=$?"
if ! ps aux | grep -v grep | grep -q 't21_first42_4gpu.sh'; then
  nohup bash "$S/t21_first42_4gpu.sh" >/dev/null 2>&1 &
  echo "launcher_pid=$!"
fi
sleep 25
echo "--- procs ---"; ps aux | grep -E 't21_runner|p0_ncm' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- gpu0 log ---"; tail -3 "$OUT/logs/gpu0.log" 2>/dev/null
echo T21_4GPU_LAUNCHED
