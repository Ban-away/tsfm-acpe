#!/bin/bash
# 等待GPU0空闲（t16 extrap full完成后）→启动P1-B 5run
S=/root/autodl-tmp/code/scripts/three_state_c0
while true; do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  if [ "$MEM" -lt 500 ]; then
    if ! ps aux | grep -v grep | grep -q 'p1b_arm_queue.sh 0'; then
      nohup bash "$S/p1b_arm_queue.sh" 0 42 123 456 789 2024 >/dev/null 2>&1 &
      echo "p1b launched on GPU0 $(date '+%F %T') mem=$MEM"
      break
    fi
  fi
  sleep 120
done
