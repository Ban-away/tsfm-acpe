#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
nohup /root/miniconda3/bin/python "$S/t22_frozen.py" --source-seed 42 --tier frozen --gpu 0 --out-dir "$OUT" > "$OUT/logs/frozen_s42.log" 2>&1 &
echo "t22_frozen_pid=$!"
sleep 20
tail -6 "$OUT/logs/frozen_s42.log"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
echo T22_LAUNCHED
