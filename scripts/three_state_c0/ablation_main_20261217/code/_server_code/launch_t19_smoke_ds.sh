#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_smoke_ds
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
nohup /root/miniconda3/bin/python "$S/t19_runner.py" --variant HPTLPT --arm full --seed 42 --ep 2 --gpu 0 --out-dir "$OUT" > "$OUT/logs/smoke.log" 2>&1 &
echo "smoke_pid=$!"
sleep 30
grep -o 'orig_healthy=[0-9]* downsampled=[0-9]* train_win=[0-9]* val_win=[0-9]*' "$OUT/logs/smoke.log" 2>/dev/null
tail -2 "$OUT/logs/smoke.log"
