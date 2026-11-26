#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
CM=/root/autodl-tmp/scripts/p0_cmapss.py
LOG=/root/autodl-tmp/logs_results/cmapss_gpu0.log
echo "[cm0] armed $(date), waiting 方案A done" >> "$Q"
while ! (grep -q '\[ncm0\] DONE' "$Q" && grep -q '\[ncm1\] DONE' "$Q"); do sleep 60; done
echo "[cm0] start C-MAPSS FD004 A/D x5 $(date)" >> "$Q"
for s in 42 123 456 789 2024; do
  echo "[cm0] FD004_A_s$s start $(date)" >> "$Q"
  $PY $CM --dataset FD004 --exp finetune --no-film --seed $s --tag cm_FD004_A_s$s >> "$LOG" 2>&1
  echo "[cm0] FD004_A_s$s exit=$? $(date)" >> "$Q"
  echo "[cm0] FD004_D_s$s start $(date)" >> "$Q"
  $PY $CM --dataset FD004 --exp finetune --seed $s --tag cm_FD004_D_s$s >> "$LOG" 2>&1
  echo "[cm0] FD004_D_s$s exit=$? $(date)" >> "$Q"
done
echo "[cm0] DONE $(date)" >> "$Q"
