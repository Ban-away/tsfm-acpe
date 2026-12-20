#!/bin/bash
# t18门控: t18_gate.sh <gpu> <interp|extrap> — full s42终态→验收合格→排队其余19run
# 修复(captain授权可回退2026-12-19): 原仅查文件存在(含FAILED)即放行无校验;现FAILED停止+放行前trial_check验收
GPU=$1; GRP=$2
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
S=/root/autodl-tmp/code/scripts/three_state_c0
PY=/root/miniconda3/bin/python
Q=$OUT/logs/queue_gpu$GPU.log
TRIAL=t18_${GRP}_full_s42
while [ ! -f "$OUT/per_seed/$TRIAL.json" ] && [ ! -f "$OUT/per_seed/$TRIAL.FAILED.json" ]; do
  sleep 60
done
if [ -f "$OUT/per_seed/$TRIAL.FAILED.json" ]; then
  echo "[gate] $GRP full s42 FAILED — STOP no release $(date '+%F %T')" >> "$Q"; exit 1
fi
if ! $PY "$S/trial_check_t18.py" "$TRIAL" >> "$Q" 2>&1; then
  echo "[gate] $GRP full s42 trial_check FAIL — STOP no release $(date '+%F %T')" >> "$Q"; exit 1
fi
echo "[gate] $GRP full s42 terminal + trial_check PASS $(date '+%F %T')" >> "$Q"
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" full 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" nofilm 42 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" scale 42 123 456 789 2024
bash "$S/t18_arm_queue.sh" "$GPU" "$GRP" shift 42 123 456 789 2024
