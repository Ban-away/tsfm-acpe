#!/bin/bash
# v0queue20_driver：两条链并行
#   GPU0 链：等 e5_arms 全部退出 -> 跑 c16_gpu0.txt（5 run）
#   GPU1 链：等 c12_shortcut_break 全部退出 -> 跑 c16_gpu1.txt（4 run）
cd /root/autodl-tmp || exit 1
M=logs_results/v0queue20_driver.progress
: > $M
echo "[$(date +%H:%M:%S)] DRIVER start" >> $M

( while pgrep -f "e5_arms.py" > /dev/null; do sleep 60; done
  echo "[$(date +%H:%M:%S)] GPU0 链开始：E5 已退出" >> $M
  bash v0queue20_c16.sh 0 c16_gpu0.txt g0
  echo "[$(date +%H:%M:%S)] GPU0 链结束" >> $M ) &

( while pgrep -f "c12_shortcut_break.py" > /dev/null; do sleep 60; done
  echo "[$(date +%H:%M:%S)] GPU1 链开始：C12 已退出" >> $M
  bash v0queue20_c16.sh 1 c16_gpu1.txt g1
  echo "[$(date +%H:%M:%S)] GPU1 链结束" >> $M ) &

wait
echo "[$(date +%H:%M:%S)] DRIVER ALL DONE" >> $M
