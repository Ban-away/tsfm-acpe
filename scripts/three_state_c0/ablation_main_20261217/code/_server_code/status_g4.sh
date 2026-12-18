#!/bin/bash
# t5 G4 进度核查
date '+%F %T'
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position
echo "--- queue gpu0 ---"; cat "$Q/logs/queue_gpu0.log"
echo "--- queue gpu1 ---"; cat "$Q/logs/queue_gpu1.log"
echo "--- per_seed ---"; ls "$Q/per_seed/" 2>/dev/null
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- running logs tail ---"
for t in g4_concat_s123 g4_concat_s456 g4_concat_s789 g4_concat_s2024 g4_repr_s123 g4_repr_s456 g4_repr_s789 g4_repr_s2024 g4_resid_s42 g4_resid_s123 g4_resid_s456 g4_resid_s789 g4_resid_s2024; do
  if [ -f "$Q/logs/$t.log" ] && [ ! -f "$Q/per_seed/$t.json" ] && [ ! -f "$Q/per_seed/$t.FAILED.json" ]; then
    echo "[$t] $(tail -c 220 "$Q/logs/$t.log" | tr '\n' ' ')"
  fi
done
echo "--- gate log ---"; tail -5 "$Q/logs/gate.log" 2>/dev/null
echo "--- procs ---"; ps aux | grep -E 'g4_arm_queue|g4_resid_gate|g4_concat_gate|g4_autofinish' | grep -v grep | awk '{print $2, $12, $13, $14, $15, $16, $17}'
