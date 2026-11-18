#!/bin/bash
while pgrep -f e6_tsb_ad > /dev/null 2>&1; do sleep 30; done
nohup bash /root/autodl-tmp/queue_gpu3.sh > /root/autodl-tmp/queue_gpu3_runner.log 2>&1 &
echo "GPU3 queue started after E6: $(date)" >> /root/autodl-tmp/queue_gpu3.log
