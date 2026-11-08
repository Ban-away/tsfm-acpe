#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY=/root/miniconda3/bin/python
E3_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py"
E2_SCRIPT="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py"
LOGDIR_E3="/root/autodl-tmp/logs_results/E3_工况处理四臂"
LOGDIR_E2="/root/autodl-tmp/logs_results/E2_跨失效模式迁移"

echo "[$(date)] GPU1: Starting E3 B42 (NaN guard enabled)"
$PY "$E3_SCRIPT" --arm B --seed 42 > "$LOGDIR_E3/e3_armB_seed42_v3.log" 2>&1
echo "[$(date)] GPU1: E3 B42 done"

echo "[$(date)] GPU1: Starting E3 A456"
$PY "$E3_SCRIPT" --arm A --seed 456 > "$LOGDIR_E3/e3_armA_seed456_v3.log" 2>&1
echo "[$(date)] GPU1: E3 A456 done"

echo "[$(date)] GPU1: Resuming E2 (DS04/06/08a/08c → DS02)"
for SEED in 42 123 456; do
  for DS in DS04 DS06 DS08a DS08c; do
    RESULT="$LOGDIR_E2/e2_${DS}_to_DS02_seed${SEED}.json"
    if [ -f "$RESULT" ]; then
      echo "[$(date)] GPU1: ${DS}->DS02 seed=$SEED already done, skip"
      continue
    fi
    echo "[$(date)] GPU1: ${DS}->DS02 seed=$SEED"
    $PY "$E2_SCRIPT" --train_ds $DS --test_ds DS02 --seed $SEED > "$LOGDIR_E2/e2_${DS}_to_DS02_seed${SEED}.log" 2>&1
    echo "[$(date)] GPU1: ${DS}->DS02 DONE"
  done
done
echo "[$(date)] GPU1: E2 resume complete"
