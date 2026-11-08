#!/bin/bash
# T-S3 学习曲线：4个frac × 1 seed = 4 runs，双卡并行
PY=/root/miniconda3/bin/python
SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/ts3_learning_curve.py"
OUTDIR="/root/autodl-tmp/logs_results"

export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# GPU0: frac=25%, 75%
for FRAC in 0.25 0.75; do
  echo "[$(date)] GPU0: frac=$FRAC"
  CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT" --frac $FRAC --seed 42 > "$OUTDIR/ts3_frac${FRAC}_seed42.log" 2>&1
  echo "[$(date)] GPU0: frac=$FRAC done"
done

# GPU1: frac=50%, 100%
for FRAC in 0.50 1.00; do
  echo "[$(date)] GPU1: frac=$FRAC"
  CUDA_VISIBLE_DEVICES=1 $PY "$SCRIPT" --frac $FRAC --seed 42 > "$OUTDIR/ts3_frac${FRAC}_seed42.log" 2>&1
  echo "[$(date)] GPU1: frac=$FRAC done"
done
echo "[$(date)] T-S3 ALL DONE"
