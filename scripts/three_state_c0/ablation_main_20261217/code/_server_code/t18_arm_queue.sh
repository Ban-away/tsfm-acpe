#!/bin/bash
# t18 队列: t18_arm_queue.sh <gpu> <interp|extrap> <full|nofilm|scale|shift> <seeds...>
GPU=$1; GRP=$2; ARM=$3; shift 3
case $ARM in
  full) EXTRA="" ;;
  nofilm) EXTRA="--no-film" ;;
  scale) EXTRA="--film-mode scale" ;;
  shift) EXTRA="--film-mode shift" ;;
  *) echo "bad arm"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
R=/root/autodl-tmp/code/scripts/three_state_c0/t18_runner.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=t18_${GRP}_${ARM}_s${s}
  if [ -f "$OUT/per_seed/$TAG.json" ] || [ -f "$OUT/per_seed/$TAG.FAILED.json" ]; then
    echo "[$TAG] skip terminal" >> "$Q"; continue
  fi
  if ps aux | grep -v grep | grep -q -- "--tag $TAG"; then
    echo "[$TAG] skip running" >> "$Q"; continue
  fi
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $R --exp finetune --ep 300 --seed "$s" --tag "$TAG" --pointwise-drop "$GRP" $EXTRA --save-ckpt full --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  echo "[$TAG] exit=$? $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $GRP $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
