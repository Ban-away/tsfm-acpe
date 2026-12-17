#!/bin/bash
# G3 逐窗标准化臂队列: g3_arm_queue.sh <gpu> <seeds...>
GPU=$1; shift
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=g3_perwin_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --input-norm perwindow --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  rc=$?
  echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU perwin] ALL_DONE $(date '+%F %T')" >> "$Q"
