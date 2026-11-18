#!/bin/bash
# q24a（GPU0）：FD001 单工况零增益对照补种子 s123/456/789/2024（A/D 各 4）→ E5 m2fix s123/456
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q24.progress
echo "[$(date +%H:%M:%S)] q24a start on GPU0" >> $LOG
for s in 123 456 789 2024; do
  for a in A D; do
    L=logs_results/fd00xarmed_fd001_${a}_s${s}.log
    CUDA_VISIBLE_DEVICES=0 $P fd00x_armed.py --dataset fd001 --arm $a --seed $s >> $L 2>&1
    echo "[$(date +%H:%M:%S)] DONE fd001_${a}_s${s} (exit $?)" >> $LOG
  done
done
echo "[$(date +%H:%M:%S)] q24a FD001 block done" >> $LOG
for s in 123 456; do
  L=logs_results/e5_m2fix_s${s}.log
  CUDA_VISIBLE_DEVICES=0 $P e5_arms.py --arm m2 --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed $s \
      --out /root/autodl-tmp/logs_results/e5_m2fix_seed${s}.json > $L 2>&1
  echo "[$(date +%H:%M:%S)] DONE e5_m2fix_s${s} (exit $?)" >> $LOG
done
echo "[$(date +%H:%M:%S)] q24a ALL DONE" >> $LOG
