#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
FD=/root/autodl-tmp/scripts/p0_fdi.py
LOG=/root/autodl-tmp/logs_results/fdi_gpu1.log
echo "[fd0] armed $(date), waiting 方案A done (GPU1 parallel)" >> "$Q"
while ! (grep -q '\[ncm0\] DONE' "$Q" && grep -q '\[ncm1\] DONE' "$Q"); do sleep 60; done
echo "[fd0] start FDI-DS04 A/D x5 (sensor-fault side) $(date)" >> "$Q"
for s in 42 123 456 789 2024; do
  echo "[fd0] FDI_A_s$s start $(date)" >> "$Q"
  $PY $FD --exp finetune --no-film --seed $s --tag fdDS04_A_s$s >> "$LOG" 2>&1
  echo "[fd0] FDI_A_s$s exit=$? $(date)" >> "$Q"
  echo "[fd0] FDI_D_s$s start $(date)" >> "$Q"
  $PY $FD --exp finetune --seed $s --tag fdDS04_D_s$s >> "$LOG" 2>&1
  echo "[fd0] FDI_D_s$s exit=$? $(date)" >> "$Q"
done
echo "[fd0] DONE $(date)" >> "$Q"
