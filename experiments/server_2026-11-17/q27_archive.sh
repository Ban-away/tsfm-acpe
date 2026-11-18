#!/bin/bash
# q27：等 q26 全部收工 → 打包 logs_results → 保留 tar.gz 于服务器
LOG=/root/autodl-tmp/logs_results/q27.progress
echo "[$(date +%H:%M:%S)] q27 start, waiting q26" >> $LOG
while ! grep -q 'q26 ALL DONE' /root/autodl-tmp/logs_results/q26.progress 2>/dev/null; do sleep 60; done
sleep 10
cd /root/autodl-tmp
echo "[$(date +%H:%M:%S)] tar begin" >> $LOG
tar czf logs_results_archive_2026-11-17.tar.gz logs_results >> $LOG 2>&1
echo "[$(date +%H:%M:%S)] tar done rc=$? size=$(ls -lh logs_results_archive_2026-11-17.tar.gz | awk '{print $5}')" >> $LOG
md5sum logs_results_archive_2026-11-17.tar.gz >> $LOG
find logs_results -name '*.json' | wc -l > /root/autodl-tmp/archive_json_count.txt
find logs_results -name '*.log' | wc -l > /root/autodl-tmp/archive_log_count.txt
echo "[$(date +%H:%M:%S)] q27 ALL DONE" >> $LOG
