#!/bin/bash
# q28：分卷流式压缩（不落完整大文件），每卷 700M
L=/root/autodl-tmp/arch
mkdir -p $L && rm -f $L/*
cd /root/autodl-tmp
echo "[$(date +%H:%M:%S)] pack begin" > $L/pack.progress
tar czf - logs_results 2>/dev/null | split -b 700M - $L/part_
echo "[$(date +%H:%M:%S)] pack done rc=$?" >> $L/pack.progress
find logs_results -name '*.json' | wc -l > $L/json_count.txt
find logs_results -name '*.log' | wc -l > $L/log_count.txt
find logs_results -type f | wc -l > $L/all_count.txt
ls -l $L/part_* | awk '{print $9, $5}' > $L/parts.txt
du -sh $L >> $L/pack.progress
df -h /root/autodl-tmp | tail -1 >> $L/pack.progress
echo "[$(date +%H:%M:%S)] PACK ALL DONE" >> $L/pack.progress
