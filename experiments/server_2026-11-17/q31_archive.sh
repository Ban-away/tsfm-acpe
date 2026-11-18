#!/bin/bash
# q31：打包 logs_results → 单包 tar.gz（磁盘扩容后空间充足），记录 MD5 与条目数
cd /root/autodl-tmp || exit 1
L=arch_2026-11-17.progress
echo "[$(date +%H:%M:%S)] pack start" > $L
nice -n 19 tar czf logs_results_archive_2026-11-17.tar.gz logs_results 2>pack_err.txt
echo "[$(date +%H:%M:%S)] pack exit=$?" >> $L
ls -l logs_results_archive_2026-11-17.tar.gz | awk '{print "size="$5}' >> $L
md5sum logs_results_archive_2026-11-17.tar.gz >> $L
echo "json=$(find logs_results -name '*.json' | wc -l) log=$(find logs_results -name '*.log' | wc -l) all=$(find logs_results -type f | wc -l)" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
echo "[$(date +%H:%M:%S)] PACK ALL DONE" >> $L
