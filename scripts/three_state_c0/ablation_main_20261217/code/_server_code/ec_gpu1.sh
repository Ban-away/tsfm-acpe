#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
E2=/root/autodl-tmp/scripts/e2_transfer_v2.py
LOG=/root/autodl-tmp/logs_results/ec_gpu1.log
echo "[ec1] armed $(date), waiting ea5-1 DONE" >> "$Q"
while ! grep -q '\[ea5-1\] DONE' "$Q"; do sleep 60; done
echo "[ec1] start E-C random $(date)" >> "$Q"
for ds in DS01 DS03; do for s in 42 123 456; do
  echo "[ec1] random_${ds}_s${s} start $(date)" >> "$Q"
  $PY $E2 --train_ds $ds --test_ds DS02 --init random --seed $s >> "$LOG" 2>&1
  echo "[ec1] random_${ds}_s${s} exit=$? $(date)" >> "$Q"
done; done
echo "[ec1] DONE $(date)" >> "$Q"
