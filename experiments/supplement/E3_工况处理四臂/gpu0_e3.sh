#!/bin/bash
# E3 GPU0 编排脚本：依次跑 Arm A → Arm B（3种子）
# 每个~60min，共6个~6h
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY=/root/miniconda3/bin/python
SCRIPT="/root/autodl-tmp/code/experiments/supplement/E3_工况处理四臂/e3_four_arm.py"
LOGDIR="/root/autodl-tmp/logs_results/E3_工况处理四臂"

mkdir -p "$LOGDIR"

for SEED in 42 123 456; do
    for ARM in A B; do
        echo "[$(date)] GPU0: Arm $ARM seed $SEED ==="
        $PY "$SCRIPT" --arm $ARM --seed $SEED > "$LOGDIR/e3_arm${ARM}_seed${SEED}.log" 2>&1
        echo "[$(date)] GPU0: Arm $ARM seed $SEED DONE"
        echo ""
    done
done
echo "[$(date)] GPU0 ALL DONE"
