#!/bin/bash
# q25b（GPU1）：等 q24b 退出 → FD002 D-shuf 对照 4 种子
# FD002 是 D 臂负增益的数据集（ΔAUC −0.019），D-shuf 应给出 ≈D 或更差。
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q25.progress
while pgrep -f 'q24b_gpu1[.]sh' > /dev/null; do sleep 60; done
echo "[$(date +%H:%M:%S)] q24b released, q25b start on GPU1" >> $LOG
for s in 42 123 456 789; do
  L=logs_results/fd00xarmed_fd002_Dshuf_s${s}.log
  CUDA_VISIBLE_DEVICES=1 $P fd00x_shuf.py --dataset fd002 --arm Dshuf --seed $s >> $L 2>&1
  echo "[$(date +%H:%M:%S)] DONE fd002_Dshuf_s${s} (exit $?)" >> $LOG
done
echo "[$(date +%H:%M:%S)] q25b ALL DONE" >> $LOG
