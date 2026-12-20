#!/bin/bash
Q=/root/autodl-tmp/logs_results/program_queue.log
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
PY=/root/miniconda3/bin/python
E2=/root/autodl-tmp/scripts/e2_transfer_v2.py
LOG=/root/autodl-tmp/logs_results/ec_gpu0.log
echo "[ec0] armed $(date), waiting ea5-0 DONE" >> "$Q"
while ! grep -q '\[ea5-0\] DONE' "$Q"; do sleep 60; done
echo "[ec0] start E-C pretrained $(date)" >> "$Q"
for ds in DS01 DS03; do for s in 42 123 456; do
  echo "[ec0] pretrained_${ds}_s${s} start $(date)" >> "$Q"
  $PY $E2 --train_ds $ds --test_ds DS02 --init pretrained --seed $s >> "$LOG" 2>&1
  echo "[ec0] pretrained_${ds}_s${s} exit=$? $(date)" >> "$Q"
done; done
echo "[ec0] DONE $(date)" >> "$Q"
