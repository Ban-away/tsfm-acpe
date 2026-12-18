#!/bin/bash
# 修复验证：对全部已终态OK run重跑trial_check_g6（不重训）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
PY=/root/miniconda3/bin/python
S=/root/autodl-tmp/code/scripts/three_state_c0
OK=""
for f in "$OUT"/per_seed/*.json; do
  b=$(basename "$f" .json)
  case "$b" in *.FAILED) continue;; esac
  OK="$OK $b"
done
cd "$S" || exit 1
$PY trial_check_g6.py $OK
echo "RERUN_EXIT=$?"
