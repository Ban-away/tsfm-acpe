#!/bin/bash
# t2: 试跑合格后排队其余4种子×2臂；GPU0 队列末尾追加 noFiLM s456 BS64 补跑。
cd /root/autodl-tmp/code || exit 1
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash -c "bash $S/g1_arm_queue.sh 0 scale 123 456 789 2024; bash $S/g1_no_queue.sh 0" >/dev/null 2>&1 &
echo "gpu0_chain_pid=$!"
nohup bash "$S/g1_arm_queue.sh" 1 shift 123 456 789 2024 >/dev/null 2>&1 &
echo "gpu1_pid=$!"
sleep 3
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G1_film_branch/logs
tail -1 "$Q/queue_gpu0.log"; tail -1 "$Q/queue_gpu1.log"
echo REST_LAUNCHED
