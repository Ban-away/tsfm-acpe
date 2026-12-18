#!/bin/bash
# G6 队列: g6_arm_queue.sh <gpu> <interp|extrap> <nofilm|scale|shift|full> <seeds...>
GPU=$1; GRP=$2; ARM=$3; shift 3
case $ARM in
  nofilm) EXTRA="--no-film" ;;
  scale) EXTRA="--film-mode scale" ;;
  shift) EXTRA="--film-mode shift" ;;
  full) EXTRA="" ;;
  *) echo "bad arm $ARM"; exit 1 ;;
esac
PY=/root/miniconda3/bin/python
NCM=/root/autodl-tmp/code/scripts/three_state_c0/p0_ncm.py
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
Q=$OUT/logs/queue_gpu$GPU.log
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for s in "$@"; do
  TAG=g6_${GRP}_${ARM}_s${s}
  echo "[$TAG] start $(date '+%F %T')" >> "$Q"
  $PY $NCM --exp finetune --ep 300 --seed "$s" --tag "$TAG" --holdout "$GRP" $EXTRA --save-ckpt full --out-dir "$OUT" > "$OUT/logs/$TAG.log" 2>&1
  rc=$?
  echo "[$TAG] exit=$rc $(date '+%F %T')" >> "$Q"
done
echo "[gpu$GPU $GRP $ARM] ALL_DONE $(date '+%F %T')" >> "$Q"
