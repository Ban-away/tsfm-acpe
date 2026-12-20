#!/bin/bash
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T22_transfer
# 隔离旧泄漏记录（npz分数有效可重算，分区/阈值修正后重算指标）
if [ -d "$OUT/per_seed" ] && [ "$(ls -A $OUT/per_seed 2>/dev/null)" ]; then
  mkdir -p "$OUT/_leaked_quarantine"
  mv "$OUT/per_seed" "$OUT/_leaked_quarantine/per_seed_$(date +%s)" 2>/dev/null
  mv "$OUT/raw_scores" "$OUT/_leaked_quarantine/raw_scores_$(date +%s)" 2>/dev/null
  mv "$OUT/summary" "$OUT/_leaked_quarantine/summary_$(date +%s)" 2>/dev/null
  mkdir -p "$OUT/per_seed" "$OUT/raw_scores" "$OUT/summary"
  echo "old leaked records quarantined"
fi
mkdir -p "$OUT/logs"
export PYTHONPATH=/root/autodl-tmp/code/src
/root/miniconda3/bin/python -m py_compile "$S/t22_frozen.py" "$S/p1a_eval.py" "$S/t22_score_audit.py" && echo COMPILE_OK
# 先DS02自迁移核验（前台等待结果）
/root/miniconda3/bin/python "$S/t22_frozen.py" --source-seed 42 --gpu 0 --out-dir "$OUT" --targets DS02 > "$OUT/logs/selfcheck_s42.log" 2>&1
echo "SELFCHECK_EXIT=$?"
tail -8 "$OUT/logs/selfcheck_s42.log"
