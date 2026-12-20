#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
if ! ps aux | grep -v grep | grep -q 't22_seed_queue.sh'; then
  nohup bash "$S/t22_seed_queue.sh" >/dev/null 2>&1 &
  echo "t22_seed_queue_pid=$!"
fi
sleep 15
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer
tail -2 "$O/logs/seed_queue.log" 2>/dev/null
tail -2 "$O/logs/targets_s123.log" 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0
echo T22_SEEDS_LAUNCHED
