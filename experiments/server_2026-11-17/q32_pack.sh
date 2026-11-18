#!/bin/bash
# q32：只归档实验产物（排除 *.pt 检查点，13G→约47M）
cd /root/autodl-tmp || exit 1
L=arch_2026-11-17.progress
echo "[$(date +%H:%M:%S)] pack start (exclude *.pt)" > $L
find logs_results -name '*.pt' -printf '%10s %p\n' | sort -rn > pt_inventory.txt
nice -n 19 tar czf logs_results_archive_2026-11-17.tar.gz --exclude='*.pt' logs_results 2>pack_err.txt
rc=$?
echo "[$(date +%H:%M:%S)] pack exit=$rc" >> $L
echo "size=$(stat -c %s logs_results_archive_2026-11-17.tar.gz)" >> $L
md5sum logs_results_archive_2026-11-17.tar.gz >> $L
echo "json=$(find logs_results -name '*.json' | wc -l) log=$(find logs_results -name '*.log' | wc -l) all=$(find logs_results -type f -not -name '*.pt' | wc -l)" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
echo "[$(date +%H:%M:%S)] PACK ALL DONE" >> $L
