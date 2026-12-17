#!/bin/bash
# G1 单臂顺序队列: g1_arm_queue.sh <gpu> <scale|shift> <seeds...>
GPU=$1; ARM=$2; shift 2
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=g1_${ARM}_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --film-mode "$ARM" --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  rc=$?
  echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
