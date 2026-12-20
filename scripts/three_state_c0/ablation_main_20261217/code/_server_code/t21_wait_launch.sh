#!/bin/bash
# T21首种子42等待器（Codex修复④）：须GPU0整队自然结束（queue_gpu0 ALL_DONE+GPU0显存<500+无GPU0队列/门控），
# 非仅显存（防T18换种子间隙误启）；原子mkdir互斥防并发；CODEX_RELEASED须明确放行消息。
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
QLOG=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise/logs/queue_gpu0.log
mkdir -p "$OUT"
while true; do
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
  DONE=$(grep -c 'extrap shift] ALL_DONE' "$QLOG" 2>/dev/null)
  QPROC=$(ps aux | grep -v grep | grep -cE 't18_arm_queue.sh 0|t18_gate.sh 0|launch_t18_gpu0')
  if [ "$MEM" -lt 500 ] && [ "$DONE" -ge 1 ] && [ "$QPROC" -eq 0 ]; then
    if mkdir "$OUT/.t21_launch_lock" 2>/dev/null; then
      nohup bash "$S/t21_first42.sh" >/dev/null 2>&1 &
      echo "t21_first42 launched GPU0整队结束 mem=$MEM $(date '+%F %T')"
      break
    fi
  fi
  sleep 120
done
