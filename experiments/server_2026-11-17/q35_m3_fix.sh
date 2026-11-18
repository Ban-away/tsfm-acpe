#!/bin/bash
# q35：等 q33 收工 → MetroPT-3 用 alt 切分（15 段交替，test 纯窗 652）补跑 m0/m1/m2
# 冒烟先验；磁盘守卫 <6G 退出
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q35.progress
ALT=/root/autodl-tmp/data/MetroPT-3/metropt3_windows_alt.npz
echo "[$(date +%H:%M:%S)] q35 armed, waiting q33" > $L

while true; do
  if grep -q 'q33 ALL DONE' logs_results/q33.progress 2>/dev/null; then break; fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] q33 done, q35 begin" >> $L
sleep 20

freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 6 ]; then
  echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L; exit 2
fi
echo "[$(date +%H:%M:%S)] free=${freeg}G, smoke start" >> $L

CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm m1 --seed 42 --ep 1 --smoke --wins $ALT \
    --out logs_results/smoke_m3_alt.json > logs_results/smoke_m3_alt.log 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] SMOKE alt rc=$rc" >> $L
if [ $rc -ne 0 ]; then
  tail -20 logs_results/smoke_m3_alt.log >> $L
  echo "[$(date +%H:%M:%S)] SMOKE FAILED, abort q35" >> $L
  exit 3
fi
echo "[$(date +%H:%M:%S)] smoke ok, arms start" >> $L

( CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm m2 --seed 42 --ep 40 --wins $ALT \
      > logs_results/e5_m3_m2_seed42.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE m3_m2_s42 rc=$?" >> $L
  echo "[$(date +%H:%M:%S)] GPU0 block done" >> $L ) &
B0=$!
( for a in m0 m1; do
    CUDA_VISIBLE_DEVICES=1 $P e5_m3_arms.py --arm $a --seed 42 --ep 40 --wins $ALT \
        > logs_results/e5_m3_${a}_seed42.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE m3_${a}_s42 rc=$?" >> $L
  done
  echo "[$(date +%H:%M:%S)] GPU1 block done" >> $L ) &
B1=$!

wait $B0 $B1
echo "[$(date +%H:%M:%S)] q35 ALL DONE" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
