#!/bin/bash
# P1-B 队列: p1b_arm_queue.sh <gpu> <seeds...>  global×IN (--internal-in)
GPU=$1; shift
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1B_entry
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=p1b_in_s${s}
  if [ -f "$OUT/per_seed/$TAG.json" ] || [ -f "$OUT/per_seed/$TAG.FAILED.json" ]; then
    echo "[$TAG] skip terminal" >> "$Q"; continue
  fi
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --strict-stats --p1a --internal-in --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU p1b] ALL_DONE $(date '+%F %T')" >> "$Q"
