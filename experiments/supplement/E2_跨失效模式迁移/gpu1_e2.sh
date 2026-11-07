#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
SCRIPT="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py"
LOGDIR="/root/autodl-tmp/logs_results/E2_跨失效模式迁移"
mkdir -p "$LOGDIR"
for SEED in 42 123 456; do
  for DS in DS04 DS06 DS08a DS08c; do
    echo "[$(date)] GPU1: ${DS}->DS02 seed=$SEED"
    $PY "$SCRIPT" --train_ds $DS --test_ds DS02 --seed $SEED > "$LOGDIR/e2_${DS}_to_DS02_seed${SEED}.log" 2>&1
    echo "[$(date)] GPU1: ${DS}->DS02 DONE"
  done
done
echo "[$(date)] GPU1 E2 ALL DONE"
