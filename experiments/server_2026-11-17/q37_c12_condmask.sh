#!/bin/bash
# q37：等 q36（E5 逐窗分数）收工后，在 GPU0 跑 C12 条件遮蔽 ΔAUC（纯前向，零训练）
# 判据：true 条件须复现原 AUC（next_ps s42 0.9129 / next s42 0.9012），偏差 >0.005 记 FAIL
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
L=logs_results/q37.progress
echo "[$(date +%H:%M:%S)] q37 armed, waiting q36" > $L
for i in $(seq 1 90); do
  if grep -q 'q36 ALL DONE' logs_results/q36.progress 2>/dev/null; then break; fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] q36 done (or timeout), condmask begin" >> $L
freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 5 ]; then echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L; exit 2; fi
for m in next_ps next; do
  CUDA_VISIBLE_DEVICES=0 $P verify0_c12_condmask.py \
      --ck "logs_results/C12_条件短路消融/c12_${m}_s42_ck.pt" \
      --out "logs_results/verify0_c12_condmask_${m}_s42.json" \
      > logs_results/verify0_c12_condmask_${m}_s42.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE condmask_$m rc=$? size=$(stat -c %s logs_results/verify0_c12_condmask_${m}_s42.json 2>/dev/null)" >> $L
done
echo "[$(date +%H:%M:%S)] q37 ALL DONE" >> $L
