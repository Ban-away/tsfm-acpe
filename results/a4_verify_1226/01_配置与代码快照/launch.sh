#!/bin/bash
cd /root/autodl-tmp/a4_verify_1226 || exit 9
mkdir -p logs logs/jobs markers markers/jobs runs reused cache
if [ -f markers/orchestrator.claim ]; then
  echo "ALREADY_CLAIMED pid=$(cat markers/orchestrator.claim)"
else
  setsid nohup /root/miniconda3/bin/python a4_verify.py --mode orchestrate --gpus 0,1,2,3,4 --workers-per-gpu 3 > logs/orchestrator.nohup 2>&1 < /dev/null &
  echo $! > markers/orchestrator.pid
fi
sleep 14
echo "ORCH_PID_CLAIM=$(cat markers/orchestrator.claim 2>/dev/null)"
echo "ORCH_PID_BG=$(cat markers/orchestrator.pid 2>/dev/null)"
echo "---EARLY-LOG---"
tail -25 logs/orchestrator.nohup 2>/dev/null
echo "---PS---"
ps aux | grep a4_verify | grep -v grep | head -25
echo "---GPU---"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
