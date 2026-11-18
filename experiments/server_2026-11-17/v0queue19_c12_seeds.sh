#!/bin/bash
# v0queue19：GPU1 补 C12 种子（next s123/s456 -> next_ps s123/s456）
# 背景：C12 目前只有 s42 单种子，论文红线 n>=5；self 臂可复用 D 臂五种子，故只补 next 与 next_ps
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/v0queue19.progress
: > $LOG
echo "[$(date +%H:%M:%S)] QUEUE19 start (GPU1, C12 补种子)" >> $LOG

run() {
  mode=$1
  seed=$2
  echo "[$(date +%H:%M:%S)] === C12 $mode s$seed start ===" >> $LOG
  CUDA_VISIBLE_DEVICES=1 /root/miniconda3/bin/python c12_shortcut_break.py \
      --mode "$mode" --seed "$seed" --ep 300 \
      > "logs_results/c12_${mode}_s${seed}.log" 2>&1
  echo "[$(date +%H:%M:%S)] === C12 $mode s$seed done rc=$? ===" >> $LOG
}

# 先跑 next（已由 s42 验证完整跑通），再跑 next_ps
run next 123
run next 456
run next_ps 123
run next_ps 456

echo "QUEUE19_ALL_DONE" >> $LOG
