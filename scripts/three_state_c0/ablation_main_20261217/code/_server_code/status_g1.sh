#!/bin/bash
# t2 状态检查（attempt3 接管）
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch
date '+%F %T'
echo "--- queue gpu0 ---"; cat "$OUT/logs/queue_gpu0.log"
echo "--- queue gpu1 ---"; cat "$OUT/logs/queue_gpu1.log"
echo "--- per_seed files ---"; ls "$OUT/per_seed/"
echo "--- autofinish tail ---"; tail -5 "$OUT/logs/autofinish.log" 2>/dev/null
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- procs ---"; ps aux | grep -E 'p0_ncm|g1_arm_queue|g1_no_queue|g1_autofinish' | grep -v grep | awk '{print $2, $11, $12, $13, $14, $15, $16}'
echo "--- disk ---"; df -h /root/autodl-tmp | tail -1
echo "--- current run logs tail ---"
for t in g1_scale_s123 g1_scale_s456 g1_scale_s789 g1_scale_s2024 g1_no_s456 g1_shift_s456 g1_shift_s789 g1_shift_s2024; do
  if [ -f "$OUT/logs/$t.log" ] && [ ! -f "$OUT/per_seed/$t.json" ] && [ ! -f "$OUT/per_seed/$t.FAILED.json" ]; then
    echo "[$t] $(tail -c 200 "$OUT/logs/$t.log" | tr '\n' ' ')"
  fi
done
