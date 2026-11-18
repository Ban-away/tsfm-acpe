#!/bin/bash
# v0queue18：等 C12 队列跑完后，串行跑 E5 三臂（MetroPT-2022, GPU0）
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/v0queue18.progress
: > $LOG

echo "[$(date +%H:%M:%S)] 等待 C12 队列 (v0queue17_c12.sh) 退出..." >> $LOG
while pgrep -f "v0queue17_c12.sh" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] C12 队列已退出，开始 E5" >> $LOG

run() {
  arm=$1
  echo "[$(date +%H:%M:%S)] === E5 $arm start ===" >> $LOG
  CUDA_VISIBLE_DEVICES=0 /root/miniconda3/bin/python e5_arms.py \
      --arm $arm --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed 42 \
      > logs_results/e5_${arm}.log 2>&1
  echo "[$(date +%H:%M:%S)] === E5 $arm done rc=$? ===" >> $LOG
}

run m0
run m1
run m2
echo "QUEUE18_ALL_DONE" >> $LOG
