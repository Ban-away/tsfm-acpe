#!/bin/bash
# q36：E5 三臂逐窗分数落盘（纯前向，零训练）— 利用 GPU0 空档
# 每 run 约 6 min；产物 e5_sd_{arm}_s42.npz + .log
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
L=logs_results/q36.progress
echo "[$(date +%H:%M:%S)] q36 start (e5 score dump, forward only)" > $L
freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 5 ]; then echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L; exit 2; fi
for pair in m0:e5_m0_seed42_ck.pt m1:e5_m1_seed42_ck.pt m2:e5_m2fix_seed42_ck.pt; do
  a=${pair%%:*}; f=${pair##*:}
  CUDA_VISIBLE_DEVICES=0 $P e5_arms_sd.py --ck logs_results/$f --out logs_results/e5_sd_${a}_s42.npz \
      > logs_results/e5_sd_${a}_s42.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE e5_sd_$a rc=$? size=$(stat -c %s logs_results/e5_sd_${a}_s42.npz 2>/dev/null)" >> $L
done
echo "[$(date +%H:%M:%S)] q36 ALL DONE" >> $L
