#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
mkdir -p "$OUT/logs"
if ! ps aux | grep -v grep | grep -q 't21_first42.sh'; then
  nohup bash "$S/t21_first42.sh" >/dev/null 2>&1 &
  echo "t21_first42_pid=$!"
fi
sleep 20
echo "--- gate log ---"; cat "$OUT/logs/gate.log" 2>/dev/null
echo "--- first42 log ---"; tail -5 "$OUT/logs/first42.log" 2>/dev/null
echo "--- procs ---"; ps aux | grep -E 't21_runner|p0_ncm' | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T21_FIRST42_LAUNCHED
