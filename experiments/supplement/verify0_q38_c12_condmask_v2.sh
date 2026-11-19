#!/bin/bash
# q38：修正 shuf 索引 bug 后重跑 C12 条件遮蔽 ΔAUC（等 q37 收工，避免重复占卡）
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
L=logs_results/q38.progress
echo "[$(date +%H:%M:%S)] q38 armed, waiting q37" > $L
for i in $(seq 1 40); do
  if grep -q 'q37 ALL DONE' logs_results/q37.progress 2>/dev/null; then break; fi
  sleep 30
done
echo "[$(date +%H:%M:%S)] q37 done(or timeout), condmask v2 begin" >> $L
for m in next_ps next; do
  CUDA_VISIBLE_DEVICES=0 $P verify0_c12_condmask.py \
      --ck "logs_results/C12_条件短路消融/c12_${m}_s42_ck.pt" \
      --out "logs_results/verify0_c12_condmask_${m}_s42.json" \
      > logs_results/verify0_c12_condmask_${m}_s42.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE condmask_$m rc=$? size=$(stat -c %s logs_results/verify0_c12_condmask_${m}_s42.json 2>/dev/null)" >> $L
done
echo "[$(date +%H:%M:%S)] q38 ALL DONE" >> $L
