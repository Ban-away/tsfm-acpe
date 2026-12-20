#!/bin/bash
# GPU0加入T18剩余scale/shift臂（仅启新run，防重入守卫避与GPU1/2门控冲突，不重排在跑run）
S=/root/autodl-tmp/code/scripts/three_state_c0
OUT=/root/autodl-tmp/code/runs/ablation_main_20261217/T18_pointwise
mkdir -p "$OUT/logs"
nohup bash -c "bash $S/t18_arm_queue.sh 0 interp scale 42 123 456 789 2024; bash $S/t18_arm_queue.sh 0 interp shift 42 123 456 789 2024; bash $S/t18_arm_queue.sh 0 extrap scale 42 123 456 789 2024; bash $S/t18_arm_queue.sh 0 extrap shift 42 123 456 789 2024" >/dev/null 2>&1 &
echo "t18_gpu0_pid=$!"
sleep 12
tail -2 "$OUT/logs/queue_gpu0.log"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo T18_GPU0_LAUNCHED
