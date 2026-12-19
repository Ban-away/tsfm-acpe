#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
mkdir -p "$OUT/logs"
if ! ps aux | grep -v grep | grep -q 't16_arm_queue.sh 2'; then
  nohup bash "$S/t16_arm_queue.sh" 2 interp full 42 >/dev/null 2>&1 &
  echo "t16_gpu2_pid=$!"
fi
sleep 6
tail -1 "$OUT/logs/queue_gpu2.log" 2>/dev/null
tail -3 "$OUT/logs/t16_interp_full_s42.log" 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T16_LAUNCHED
