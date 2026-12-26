#!/bin/bash
cd /root/autodl-tmp/a4_verify_1226 || exit 9
mkdir -p logs logs/jobs markers markers/jobs
if [ -f markers/vm_orchestrator.claim ]; then
  echo "VM_ALREADY_CLAIMED pid=$(cat markers/vm_orchestrator.claim)"
else
  setsid nohup /root/miniconda3/bin/python a4_verify_vm.py --mode orchestrate --gpus 0,1,2,3,4 --workers-per-gpu 3 > logs/vm_orchestrate_main.log 2>&1 < /dev/null &
  echo $! > markers/vm_orchestrator.bgpid
fi
sleep 6
echo "VM_CLAIM_PID=$(cat markers/vm_orchestrator.claim 2>/dev/null)"
echo "---VM-LOG---"
tail -8 logs/vm_orchestrate_main.log 2>/dev/null
echo "---VM-HEARTBEAT---"
cat markers/vm_heartbeat.json 2>/dev/null
echo ""
echo "---FIRST-BATCH-PROGRESS---"
echo "runs_done=$(ls runs/*.unit.csv 2>/dev/null | wc -l)"
tail -4 logs/orchestrate_main.log 2>/dev/null
