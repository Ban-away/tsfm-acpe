#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T20_MUSE
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/t20_score.py" && echo COMPILE_OK
nohup $PY "$S/t20_score.py" --gpu 2 --source-seed 42 --out-dir "$OUT" > "$OUT/logs/gpu2_s42.log" 2>&1 &
echo "gpu2_pid=$!"
nohup $PY "$S/t20_score.py" --gpu 3 --source-seed 123 --out-dir "$OUT" > "$OUT/logs/gpu3_s123.log" 2>&1 &
echo "gpu3_pid=$!"
sleep 40
echo "--- procs ---"; ps aux | grep t20_score | grep -v grep | awk '{print $2, $13, $14, $15, $16}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- gpu2 log ---"; tail -3 "$OUT/logs/gpu2_s42.log"
echo T20_LAUNCHED
