#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
VOUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_verify_rng
mkdir -p "$VOUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
# 独立验证目录，不移动主结果目录；DS02固定RNG确定性逐位证明（nohup后台避SSH超时）
nohup /root/miniconda3/bin/python "$S/t22_frozen.py" --source-seed 42 --gpu 0 --out-dir "$VOUT" --targets DS02 --rng-seed 20261219 > "$VOUT/logs/ds02_verify.log" 2>&1 &
echo "verify_pid=$!"
sleep 30
tail -3 "$VOUT/logs/ds02_verify.log"
