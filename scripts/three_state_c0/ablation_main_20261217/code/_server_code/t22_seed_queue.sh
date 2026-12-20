#!/bin/bash
# T22其余4种子接续（修复版脚本：固定RNG+cal_hs核验+scoring/reproduction分列，每目标audit）
# T22不受首种子硬约束。GPU0。s42旧产物保留(audit PASS)，新种子用修复脚本。
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer
PY=/root/miniconda3/bin/python
export PYTHONPATH=/root/autodl-tmp/code/src
mkdir -p "$OUT/logs"
for ss in 123 456 789 2024; do
  echo "[t22 s$ss] start $(date '+%F %T')" >> "$OUT/logs/seed_queue.log"
  $PY "$S/t22_frozen.py" --source-seed "$ss" --gpu 0 --out-dir "$OUT" --targets DS02,DS01,DS03,DS04,DS05,DS06,DS07,DS08a,DS08c --rng-seed 20261219 > "$OUT/logs/targets_s${ss}.log" 2>&1
  echo "[t22 s$ss] exit=$? $(date '+%F %T')" >> "$OUT/logs/seed_queue.log"
done
echo "[t22 all seeds] ALL_DONE $(date '+%F %T')" >> "$OUT/logs/seed_queue.log"
