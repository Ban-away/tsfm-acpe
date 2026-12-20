#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1
PY=/root/miniconda3/bin/python
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/p0_ncm.py" "$S/t21_noncross_runner.py" && echo COMPILE_OK
nohup $PY "$S/t21_noncross_runner.py" --dataset DS04 --arm full --gpu 2 --seed 42 --out-dir "$OUT" > "$OUT/logs/gpu2_ds04_full.log" 2>&1 &
echo "gpu2_pid=$!"
nohup $PY "$S/t21_noncross_runner.py" --dataset DS04 --arm no --gpu 3 --seed 42 --out-dir "$OUT" > "$OUT/logs/gpu3_ds04_no.log" 2>&1 &
echo "gpu3_pid=$!"
sleep 45
echo "--- procs ---"; ps aux | grep -E 't21_noncross|p0_ncm' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- gpu2 log ---"; tail -4 "$OUT/logs/gpu2_ds04_full.log"
echo NONCROSS_DS04_LAUNCHED
