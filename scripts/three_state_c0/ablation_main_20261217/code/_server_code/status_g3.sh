#!/bin/bash
# t4 G3 状态+预检
date '+%F %T'
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G3_norm_identity
echo "--- queues ---"; cat "$Q/logs/queue_gpu0.log" "$Q/logs/queue_gpu1.log" 2>/dev/null
echo "--- per_seed ---"; ls "$Q/per_seed/" 2>/dev/null
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- trial check ---"
cd /root/autodl-tmp/code/scripts/three_state_c0 || exit 1
OK=""
for t in g3_perwin_s42 g3_perwin_s123; do
  [ -f "$Q/per_seed/$t.json" ] && OK="$OK $t"
done
if [ -n "$OK" ]; then /root/miniconda3/bin/python trial_check_g3.py $OK; else echo "no terminal trial yet"; fi
