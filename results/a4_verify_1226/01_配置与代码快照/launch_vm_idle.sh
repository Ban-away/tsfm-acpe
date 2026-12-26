#!/bin/bash
cd /root/autodl-tmp/a4_verify_1226 || exit 9
# 停掉仅在等待的 vm orchestrator（无 GPU 工作损失），释放 claim
if [ -f markers/vm_orchestrator.claim ]; then
  oldpid=$(cat markers/vm_orchestrator.claim)
  kill "$oldpid" 2>/dev/null
  sleep 2
  rm -f markers/vm_orchestrator.claim
fi
mkdir -p logs logs/jobs markers markers/jobs
setsid nohup /root/miniconda3/bin/python a4_verify_vm.py --mode orchestrate --no-wait --no-merge --gpus 2,3,4 --workers-per-gpu 3 > logs/vm_orchestrate_main.log 2>&1 < /dev/null &
echo $! > markers/vm_orchestrator.bgpid
sleep 12
echo "VM_CLAIM_PID=$(cat markers/vm_orchestrator.claim 2>/dev/null)"
echo "---VM-LOG---"
tail -14 logs/vm_orchestrate_main.log 2>/dev/null
echo "---VM-LAUNCH-HEAD---"
head -c 700 markers/vm_launch_report.json 2>/dev/null
echo ""
echo "---GPU---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
