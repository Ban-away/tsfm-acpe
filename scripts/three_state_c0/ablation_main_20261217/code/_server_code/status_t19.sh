#!/bin/bash
date '+%F %T'
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T19_AGTF30
echo "--- per_seed ok ---"; ls $O/per_seed/*.json 2>/dev/null | grep -v FAILED | wc -l
echo "--- FAILED ---"; ls $O/per_seed/*.FAILED.json 2>/dev/null
echo "--- HPC no FAILED content ---"; cat $O/per_seed/t19_HPC_no_s42.FAILED.json 2>/dev/null | head -c 400
echo "--- queue log ---"; tail -8 $O/logs/queue.log 2>/dev/null
echo "--- first42 log ---"; tail -4 $O/logs/first42.log 2>/dev/null
echo "--- procs ---"; ps aux | grep t19_runner | grep -v grep | awk '{print $2, $13, $14, $15, $16, $17}'
echo "--- gpu ---"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "--- T21 AWAITING ---"; ls /root/autodl-tmp/code/runs/ablation_main_20261217/T21_N1/AWAITING_CODEX_RELEASE 2>/dev/null
