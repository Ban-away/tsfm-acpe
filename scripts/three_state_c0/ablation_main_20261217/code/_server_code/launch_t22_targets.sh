#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
nohup /root/miniconda3/bin/python "$S/t22_frozen.py" --source-seed 42 --gpu 0 --out-dir "$OUT" --targets DS01,DS03,DS04,DS05,DS06,DS07,DS08a,DS08c > "$OUT/logs/targets_s42.log" 2>&1 &
echo "t22_targets_pid=$!"
sleep 15
tail -3 "$OUT/logs/targets_s42.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i 0
echo T22_TARGETS_LAUNCHED
