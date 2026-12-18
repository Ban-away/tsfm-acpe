#!/bin/bash
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
date '+%F %T'
echo "--- pause.log ---"; cat $Q/logs/pause.log 2>/dev/null
echo "--- PAUSED flag ---"; ls $Q/PAUSED 2>/dev/null || echo NO_PAUSED_FLAG
echo "--- s123 progress ---"; tail -c 250 $Q/logs/g6_extrap_shift_s123.log | tr '\n' ' '
echo
echo "--- s123 outputs ---"; ls $Q/per_seed/g6_extrap_shift_s123* $Q/configs/g6_extrap_shift_s123* 2>/dev/null || echo none
# 无损停止孤儿s123（刚启动，无epoch或极少）
kill 92061 2>/dev/null && echo "killed orphan extrap shift s123 (just started, will rerun)"
echo "extrap_shift_s123 stopped_at_start_will_rerun_after_resume $(date '+%F %T')" >> $Q/logs/queue_gpu1.log
sleep 3
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
ps aux | grep p0_ncm | grep -v grep | wc -l
echo "terminal_count=$(ls $Q/per_seed/ | wc -l)"
