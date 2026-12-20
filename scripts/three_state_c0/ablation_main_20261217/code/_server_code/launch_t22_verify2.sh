#!/bin/bash
# 外部确定性证明：同种子20261219全量DS02评分两次（独立目录），逐位比对test_s
S=/root/autodl-tmp/code/scripts/three_state_c0
V2=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_verify_rng2
mkdir -p "$V2/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
nohup /root/miniconda3/bin/python "$S/t22_frozen.py" --source-seed 42 --gpu 0 --out-dir "$V2" --targets DS02 --rng-seed 20261219 > "$V2/logs/ds02.log" 2>&1 &
echo "verify2_pid=$!"
