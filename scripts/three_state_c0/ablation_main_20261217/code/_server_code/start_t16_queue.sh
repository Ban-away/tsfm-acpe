#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
# 试跑已合格，直接启动门控（立即检测到终态→排队其余19run）
if ! ps aux | grep -v grep | grep -q 't16_arm_queue.sh 2'; then
  nohup bash "$S/t16_gate.sh" >/dev/null 2>&1 &
  echo "t16_gate_pid=$!"
fi
sleep 8
tail -2 "$OUT/logs/queue_gpu2.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T16_QUEUE_STARTED
