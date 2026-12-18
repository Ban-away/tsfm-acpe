#!/bin/bash
# t5 phase2（phase1试跑合格后调用）：
# GPU0: resid s42试跑 → concat 123 456 789 2024
# GPU1: repr 123 456 789 2024 → 门控等待 resid s42 预检通过 → resid 123 456 789 2024
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash -c "bash $S/g4_arm_queue.sh 0 resid 42; bash $S/g4_arm_queue.sh 0 concat 123 456 789 2024" >/dev/null 2>&1 &
echo "gpu0_chain_pid=$!"
nohup bash -c "bash $S/g4_arm_queue.sh 1 repr 123 456 789 2024; bash $S/g4_resid_gate.sh 1" >/dev/null 2>&1 &
echo "gpu1_chain_pid=$!"
nohup bash "$S/g4_autofinish.sh" >/dev/null 2>&1 &
echo "autofinish_pid=$!"
sleep 3
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position/logs
tail -1 "$Q/queue_gpu0.log"; tail -1 "$Q/queue_gpu1.log"
echo G4_PHASE2_LAUNCHED
