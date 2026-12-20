#!/bin/bash
# 等待GPU0空闲→启动P1-B 5run
# 防误触发修复(captain授权可回退2026-12-19): 须t16 extrap full队列退出且5种子终态,避免换种子显存短暂释放误触发抢卡
S=/root/autodl-tmp/code/scripts/three_state_c0
T16OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
while true; do
  done16=0
  for s in 42 123 456 789 2024; do
    t=t16_extrap_full_s$s
    if [ -f "$T16OUT/per_seed/$t.json" ] || [ -f "$T16OUT/per_seed/$t.FAILED.json" ]; then done16=$((done16+1)); fi
  done
  q16=$(ps aux | grep -v grep | grep -c 't16_arm_queue.sh 0 extrap full')
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  if [ "$done16" -eq 5 ] && [ "$q16" -eq 0 ] && [ "$MEM" -lt 500 ]; then
    if ! ps aux | grep -v grep | grep -q 'p1b_arm_queue.sh 0'; then
      nohup bash "$S/p1b_arm_queue.sh" 0 42 123 456 789 2024 >/dev/null 2>&1 &
      echo "p1b launched on GPU0 $(date '+%F %T') mem=$MEM t16_extrap_full_done=$done16"
      break
    fi
  fi
  sleep 120
done
