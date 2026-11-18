#!/bin/bash
# 等GPU0空闲后跑Moirai
while true; do
    UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader -i 0 2>/dev/null | tr -d ' %')
    if [ "$UTIL" -lt 10 ]; then
        break
    fi
    sleep 30
done
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/moirai_test.py > /root/autodl-tmp/logs_results/sup_moirai_final.log 2>&1
echo "Moirai done: $(date)" >> /root/autodl-tmp/wait_moirai.log
