#!/bin/bash
# t16 队列: t16_arm_queue.sh <gpu> <interp|extrap> <full|nofilm> <seeds...>
GPU=$1; GRP=$2; ARM=$3; shift 3
case $ARM in
  full) EXTRA="" ;;
  nofilm) EXTRA="--no-film" ;;
  *) echo "bad arm"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
R=/root/autodl-tmp/code/scripts/three_state_c0/t16_runner.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=t16_${GRP}_${ARM}_s${s}
  if [ -f "$OUT/per_seed/$TAG.json" ] || [ -f "$OUT/per_seed/$TAG.FAILED.json" ]; then
    echo "[$TAG] skip already terminal $(date '+%F %T')" >> "$Q"; continue
  fi
  if ps aux | grep -v grep | grep -q -- "--tag $TAG"; then
    echo "[$TAG] skip already running $(date '+%F %T')" >> "$Q"; continue
  fi
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $R --exp finetune --ep 300 --seed "$s" --tag "$TAG" --matched-drop "$GRP" $EXTRA --save-ckpt full --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $GRP $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
