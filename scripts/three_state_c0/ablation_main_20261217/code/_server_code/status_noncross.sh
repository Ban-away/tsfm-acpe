#!/bin/bash
date '+%F %T'
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T21_noncross_round1
echo "--- scheduler proc ---"; ps aux | grep t21_noncross_scheduler | grep -v grep | awk '{print $2}'
echo "--- scheduler log ---"; tail -10 "$O/logs/scheduler.log"
echo "--- per_seed ---"; ls "$O/per_seed/"*.json 2>/dev/null | grep -v p1a_eval
echo "--- FAILED ---"; ls "$O/per_seed/"*.FAILED.json 2>/dev/null
echo "--- T19 HPTLPT sched logs ---"; tail -5 "$O/logs/sched_t19_HPTLPT_full_s42.log" 2>/dev/null; tail -5 "$O/logs/sched_t19_HPTLPT_no_s42.log" 2>/dev/null
echo "--- running runners ---"; ps aux | grep -E 't19_runner|t21_noncross_runner|p1a_cnnae|p0_ncm' | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
