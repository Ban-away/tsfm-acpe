#!/bin/bash
# P1-A Chronos臂队列: p1a_arm_queue.sh <gpu> <full|no> <seeds...>
GPU=$1; ARM=$2; shift 2
case $ARM in
  full) EXTRA="" ;;
  no) EXTRA="--no-film" ;;
  *) echo "bad arm"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/P1A_strict
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=p1a_${ARM}_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --strict-stats --p1a $EXTRA --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
