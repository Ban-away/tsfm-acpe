#!/bin/bash
# t5 phase2修订（captain批准自主推进）：GPU1立即 resid试跑→repr其余→门控resid其余；
# GPU0 门控等 concat s42 终态后跑 concat 其余。
S=/root/autodl-tmp/code/scripts/three_state_c0
nohup bash -c "bash $S/g4_arm_queue.sh 1 resid 42; bash $S/g4_arm_queue.sh 1 repr 123 456 789 2024; bash $S/g4_resid_gate.sh 1" >/dev/null 2>&1 &
echo "gpu1_chain_pid=$!"
nohup bash "$S/g4_concat_gate.sh" 0 >/dev/null 2>&1 &
echo "gpu0_gate_pid=$!"
nohup bash "$S/g4_autofinish.sh" >/dev/null 2>&1 &
echo "autofinish_pid=$!"
sleep 4
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G4_mod_position/logs
tail -1 "$Q/queue_gpu1.log"
echo G4_PHASE2_REV_LAUNCHED
