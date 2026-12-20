#!/bin/bash
# T19首种子42等待器：T21首轮完成(AWAITING存在)+4卡空闲→t19_first42_4gpu.sh（下采样10run）
S=/root/autodl-tmp/code/scripts/three_state_c0
T21=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30
while true; do
  T21DONE=0; [ -f "$T21/AWAITING_CODEX_RELEASE" ] && T21DONE=1
  FREE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1<500{n++}END{print n+0}')
  if [ "$T21DONE" -eq 1 ] && [ "$FREE" -ge 4 ]; then
    if mkdir "$OUT/.t19_launch_lock" 2>/dev/null; then
      nohup bash "$S/t19_first42_4gpu.sh" >/dev/null 2>&1 &
      echo "t19_first42 launched (T21 done, 4 GPU free) $(date '+%F %T')"
      break
    fi
  fi
  sleep 120
done
