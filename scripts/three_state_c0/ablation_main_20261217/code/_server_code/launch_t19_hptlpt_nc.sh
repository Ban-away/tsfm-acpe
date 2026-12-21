#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
$PY -m py_compile "$S/t19_runner.py" && echo COMPILE_OK
# 清除崩溃残留锁（NameError前未建锁,保险清理）
rmdir "$OUT/.lock_t19_HPTLPT_full_s42" "$OUT/.lock_t19_HPTLPT_no_s42" 2>/dev/null
nohup $PY "$S/t19_runner.py" --noncross-flight --variant HPTLPT --arm full --gpu 2 --seed 42 --out-dir "$OUT" > "$OUT/logs/gpu2_hptlpt_full.log" 2>&1 &
echo "gpu2_pid=$!"
nohup $PY "$S/t19_runner.py" --noncross-flight --variant HPTLPT --arm no --gpu 3 --seed 42 --out-dir "$OUT" > "$OUT/logs/gpu3_hptlpt_no.log" 2>&1 &
echo "gpu3_pid=$!"
sleep 50
echo "--- procs ---"; ps aux | grep t19_runner | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17, $18}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- gpu2 log ---"; tail -4 "$OUT/logs/gpu2_hptlpt_full.log"
echo T19_HPTLPT_NC_LAUNCHED
