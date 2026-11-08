#!/bin/bash
# 等B42完成→跑A456→恢复E2 GPU1
B42_JSON="/root/autodl-tmp/logs_results/E3_工况处理四臂/e3_B_corrected_seed42.json"
A456_JSON="/root/autodl-tmp/logs_results/E3_工况处理四臂/e3_A_none_seed456.json"
PY=/root/miniconda3/bin/python
E3="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py"
E2="/root/autodl-tmp/code/experiments/supplement/E2_跨失效模式迁移/e2_transfer.py"
L3="/root/autodl-tmp/logs_results/E3_工况处理四臂"
L2="/root/autodl-tmp/logs_results/E2_跨失效模式迁移"
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

echo "[$(date)] Waiting for B42..."
while [ ! -f "$B42_JSON" ]; do sleep 60; done
echo "[$(date)] B42 done! Starting A456..."
$PY "$E3" --arm A --seed 456 > "$L3/e3_armA_seed456_final.log" 2>&1
echo "[$(date)] A456 done! Resuming E2..."
for SEED in 42 123 456; do
  for DS in DS04 DS06 DS08a DS08c; do
    [ -f "$L2/e2_${DS}_to_DS02_seed${SEED}.json" ] && continue
    echo "[$(date)] E2: ${DS}->DS02 seed=$SEED"
    $PY "$E2" --train_ds $DS --test_ds DS02 --seed $SEED > "$L2/e2_${DS}_to_DS02_seed${SEED}.log" 2>&1
  done
done
echo "[$(date)] ALL DONE"
