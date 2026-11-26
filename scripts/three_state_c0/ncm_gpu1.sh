#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/scripts/p0_ncm.py
LOG=/root/autodl-tmp/logs_results/ncm_gpu1.log
echo "[ncm1] armed $(date), waiting E-C done" >> "$Q"
while ! (grep -q '\[ec0\] DONE' "$Q" && grep -q '\[ec1b\] DONE' "$Q"); do sleep 60; done
echo "[ncm1] start DS07 A/D x5 $(date)" >> "$Q"
for s in 42 123 456 789 2024; do
  echo "[ncm1] DS07_A_s$s start $(date)" >> "$Q"
  $PY $NCM --dataset DS07 --exp finetune --no-film --seed $s --tag ncm_DS07_A_s$s >> "$LOG" 2>&1
  echo "[ncm1] DS07_A_s$s exit=$? $(date)" >> "$Q"
  echo "[ncm1] DS07_D_s$s start $(date)" >> "$Q"
  $PY $NCM --dataset DS07 --exp finetune --seed $s --tag ncm_DS07_D_s$s >> "$LOG" 2>&1
  echo "[ncm1] DS07_D_s$s exit=$? $(date)" >> "$Q"
done
echo "[ncm1] DONE $(date)" >> "$Q"
