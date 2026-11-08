#!/bin/bash
# E-CROSS: 5个数据集4卡并行（UCI525等GPU空闲后跑）
PY=/root/miniconda3/bin/python
SCRIPT="/root/autodl-tmp/code/experiments/supplement/e_cross.py"
OUT="/root/autodl-tmp/logs_results"
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

# GPU0: Petrobras（真实燃机，最高优先）
echo "[$(date)] GPU0: Petrobras"
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT" --dataset petrobras --gpu 0 --seed 42 > "$OUT/e_cross_petrobras.log" 2>&1
echo "[$(date)] GPU0: Petrobras DONE"

# GPU1: PHM2024（多机型）
echo "[$(date)] GPU1: PHM2024"
CUDA_VISIBLE_DEVICES=1 $PY "$SCRIPT" --dataset phm2024 --gpu 1 --seed 42 > "$OUT/e_cross_phm2024.log" 2>&1
echo "[$(date)] GPU1: PHM2024 DONE"

# GPU2: HAI（ICS攻击，多源异构）
echo "[$(date)] GPU2: HAI"
CUDA_VISIBLE_DEVICES=2 $PY "$SCRIPT" --dataset hai --gpu 2 --seed 42 > "$OUT/e_cross_hai.log" 2>&1
echo "[$(date)] GPU2: HAI DONE"

# GPU3: XJTU-SY（轴承振动）
echo "[$(date)] GPU3: XJTU-SY"
CUDA_VISIBLE_DEVICES=3 $PY "$SCRIPT" --dataset xjtu --gpu 3 --seed 42 > "$OUT/e_cross_xjtu.log" 2>&1
echo "[$(date)] GPU3: XJTU-SY DONE"

# 等所有完成后跑UCI525（用第一个空闲GPU）
echo "[$(date)] UCI525 on GPU0"
CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT" --dataset uci525 --gpu 0 --seed 42 > "$OUT/e_cross_uci525.log" 2>&1
echo "[$(date)] UCI525 DONE"

echo "[$(date)] === E-CROSS ALL DONE ==="
