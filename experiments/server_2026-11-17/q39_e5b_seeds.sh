#!/bin/bash
# q39：E5b（MetroPT-3, W=600, alt 切分）补种子 123/456，双卡并行，各 3 臂
# 目的：m3 三臂 s42 的"混窗分数反向（mixed<<pure）"是否为种子噪声
# 磁盘守卫 <6G 不启；不设 --out，脚本按 arm+seed 自动命名，不会覆盖 s42
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q39.progress
ALT=/root/autodl-tmp/data/MetroPT-3/metropt3_windows_alt.npz
echo "[$(date +%H:%M:%S)] q39 start (E5b seeds 123/456)" > $L

freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 6 ]; then
  echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L; exit 2
fi
echo "[$(date +%H:%M:%S)] free=${freeg}G, launch" >> $L

( for a in m2 m1 m0; do
    CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm $a --seed 123 --ep 40 --wins $ALT \
        > logs_results/e5_m3_${a}_seed123.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE m3_${a}_s123 rc=$?" >> $L
  done
  echo "[$(date +%H:%M:%S)] GPU0 block done" >> $L ) &
B0=$!
( for a in m2 m1 m0; do
    CUDA_VISIBLE_DEVICES=1 $P e5_m3_arms.py --arm $a --seed 456 --ep 40 --wins $ALT \
        > logs_results/e5_m3_${a}_seed456.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE m3_${a}_s456 rc=$?" >> $L
  done
  echo "[$(date +%H:%M:%S)] GPU1 block done" >> $L ) &
B1=$!

wait $B0 $B1
echo "[$(date +%H:%M:%S)] q39 ALL DONE" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
