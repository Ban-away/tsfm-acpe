#!/bin/bash
# q30 自动接力：等 q29 双卡全部收工 → MetroPT-3 三臂（m0/m1/m2，token 级条件耦合验证）
# 磁盘守卫：<6G 空闲自动退出，不写坏文件
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q30.progress
echo "[$(date +%H:%M:%S)] q30 armed, waiting q29a/q29b" >> $L

while true; do
  a=$(grep -c 'q29a ALL DONE' logs_results/q29a.progress 2>/dev/null)
  b=$(grep -c 'q29b ALL DONE' logs_results/q29b.progress 2>/dev/null)
  if [ "$a" -ge 1 ] && [ "$b" -ge 1 ]; then break; fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] q29 done, q30 begin" >> $L
sleep 10

freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 6 ]; then
  echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L
  exit 2
fi

# 冒烟：m1 跑 2 epoch，确认 MetroPT-3 管线通再正式跑
CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm m1 --seed 42 --ep 2 --out logs_results/smoke_m3_m1.json \
    > logs_results/smoke_m3_m1.log 2>&1
rc=$?
echo "[$(date +%H:%M:%S)] SMOKE m3_m1 rc=$rc" >> $L
if [ $rc -ne 0 ]; then
  echo "[$(date +%H:%M:%S)] SMOKE FAILED, abort q30" >> $L
  tail -25 logs_results/smoke_m3_m1.log >> $L
  exit 3
fi

# 正式跑：GPU0 = m0 → m2；GPU1 = m1
(
  for arm in m0 m2; do
    CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm $arm --seed 42 --ep 40 \
        > logs_results/e5_m3_${arm}_seed42.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE m3_${arm}_s42 rc=$?" >> $L
  done
  echo "[$(date +%H:%M:%S)] GPU0 block done" >> $L
) &
(
  CUDA_VISIBLE_DEVICES=1 $P e5_m3_arms.py --arm m1 --seed 42 --ep 40 \
      > logs_results/e5_m3_m1_seed42.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE m3_m1_s42 rc=$?" >> $L
  echo "[$(date +%H:%M:%S)] GPU1 block done" >> $L
) &
wait
echo "[$(date +%H:%M:%S)] q30 ALL DONE" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
