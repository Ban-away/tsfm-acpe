#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/scripts/p0_ncm.py
LOG=/root/autodl-tmp/logs_results/ncm_gpu0.log
echo "[ncm0] armed $(date), waiting E-C done" >> "$Q"
while ! (grep -q '\[ec0\] DONE' "$Q" && grep -q '\[ec1b\] DONE' "$Q"); do sleep 60; done
echo "[ncm0] start DS04 A/D x5 $(date)" >> "$Q"
for s in 42 123 456 789 2024; do
  echo "[ncm0] DS04_A_s$s start $(date)" >> "$Q"
  $PY $NCM --dataset DS04 --exp finetune --no-film --seed $s --tag ncm_DS04_A_s$s >> "$LOG" 2>&1
  echo "[ncm0] DS04_A_s$s exit=$? $(date)" >> "$Q"
  echo "[ncm0] DS04_D_s$s start $(date)" >> "$Q"
  $PY $NCM --dataset DS04 --exp finetune --seed $s --tag ncm_DS04_D_s$s >> "$LOG" 2>&1
  echo "[ncm0] DS04_D_s$s exit=$? $(date)" >> "$Q"
done
echo "[ncm0] DONE $(date)" >> "$Q"
