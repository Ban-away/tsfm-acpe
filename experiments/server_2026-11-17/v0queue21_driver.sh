#!/bin/bash
# v0queue21_driver：等 C16 队列（v0queue20_driver）整体退出后，两链自动接 n>=5 补充
cd /root/autodl-tmp || exit 1
M=logs_results/v0queue21_driver.progress
: > $M
echo "[$(date +%H:%M:%S)] Q21 DRIVER start，等待 v0queue20_driver 退出..." >> $M

while pgrep -f "v0queue20_driver.sh" > /dev/null; do sleep 120; done
echo "[$(date +%H:%M:%S)] v0queue20_driver 已退出，两链开始" >> $M

( echo "[$(date +%H:%M:%S)] GPU0 链起" >> $M
  bash v0queue21_n5.sh 0 c21_gpu0.txt g0
  echo "[$(date +%H:%M:%S)] GPU0 链结束" >> $M ) &

( echo "[$(date +%H:%M:%S)] GPU1 链起" >> $M
  bash v0queue21_n5.sh 1 c21_gpu1.txt g1
  echo "[$(date +%H:%M:%S)] GPU1 链结束" >> $M ) &

wait
echo "[$(date +%H:%M:%S)] Q21 DRIVER ALL DONE" >> $M
