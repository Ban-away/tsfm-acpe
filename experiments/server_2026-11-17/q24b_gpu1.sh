#!/bin/bash
# q24b（GPU1）：FD003 单工况零增益对照补种子 s123/456/789/2024（A/D 各 4）→ E5 m2fix s789
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q24.progress
echo "[$(date +%H:%M:%S)] q24b start on GPU1" >> $LOG
for s in 123 456 789 2024; do
  for a in A D; do
    L=logs_results/fd00xarmed_fd003_${a}_s${s}.log
    CUDA_VISIBLE_DEVICES=1 $P fd00x_armed.py --dataset fd003 --arm $a --seed $s >> $L 2>&1
    echo "[$(date +%H:%M:%S)] DONE fd003_${a}_s${s} (exit $?)" >> $LOG
  done
done
echo "[$(date +%H:%M:%S)] q24b FD003 block done" >> $LOG
L=logs_results/e5_m2fix_s789.log
CUDA_VISIBLE_DEVICES=1 $P e5_arms.py --arm m2 --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed 789 \
    --out /root/autodl-tmp/logs_results/e5_m2fix_seed789.json > $L 2>&1
echo "[$(date +%H:%M:%S)] DONE e5_m2fix_s789 (exit $?)" >> $LOG
echo "[$(date +%H:%M:%S)] q24b ALL DONE" >> $LOG
