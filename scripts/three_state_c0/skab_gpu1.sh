#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
SK=/root/autodl-tmp/scripts/p0_skab.py
LOG=/root/autodl-tmp/logs_results/skab_gpu1.log
echo "[sk1] armed $(date), waiting 方案A done" >> "$Q"
while ! (grep -q '\[ncm0\] DONE' "$Q" && grep -q '\[ncm1\] DONE' "$Q"); do sleep 60; done
echo "[sk1] start SKAB A/D x5 (negative control) $(date)" >> "$Q"
for s in 42 123 456 789 2024; do
  echo "[sk1] SKAB_A_s$s start $(date)" >> "$Q"
  $PY $SK --exp finetune --no-film --seed $s --tag skAB_A_s$s >> "$LOG" 2>&1
  echo "[sk1] SKAB_A_s$s exit=$? $(date)" >> "$Q"
  echo "[sk1] SKAB_D_s$s start $(date)" >> "$Q"
  $PY $SK --exp finetune --seed $s --tag skAB_D_s$s >> "$LOG" 2>&1
  echo "[sk1] SKAB_D_s$s exit=$? $(date)" >> "$Q"
done
echo "[sk1] DONE $(date)" >> "$Q"
