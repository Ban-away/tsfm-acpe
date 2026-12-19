#!/bin/bash
date '+%F %T'
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
echo "--- t16 per_seed count ---"; ls $O/per_seed/*.json 2>/dev/null | wc -l
echo "--- queue logs ---"
for g in 0 1 2; do echo "[gpu$g] $(tail -1 $O/logs/queue_gpu$g.log 2>/dev/null)"; done
echo "--- procs (t16/p1b) ---"
ps aux | grep -E 't16_gate|t16_arm_queue|t16_runner|p1b_wait|p1b_autofinish|p0_ncm' | grep -v grep | awk '{print $2, $12, $13, $14, $15, $16, $17, $18}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- active run logs ---"
for f in $O/logs/t16_*.log; do
  b=$(basename "$f" .log)
  if [ ! -f "$O/per_seed/$b.json" ] && [ ! -f "$O/per_seed/$b.FAILED.json" ]; then
    echo "[$b] $(tail -c 120 "$f" | tr '\n' ' ')"
  fi
done
