#!/bin/bash
# q33 自动接力（等 q30 收工后）：①C12 next s2024 → n=5；②MetroPT-3 m2 补种子；
# ③MetroPT-2022 m0 基线补种子（现仅 n=1，需补到 n>=3）
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=logs_results/q33.progress
echo "[$(date +%H:%M:%S)] q33 armed, waiting q30" >> $L

while true; do
  if grep -q 'q30 ALL DONE' logs_results/q30.progress 2>/dev/null; then M3=ok; break; fi
  if grep -q 'SMOKE FAILED' logs_results/q30.progress 2>/dev/null; then M3=bad; break; fi
  if grep -q 'DISK GUARD ABORT' logs_results/q30.progress 2>/dev/null; then M3=bad; break; fi
  sleep 60
done
echo "[$(date +%H:%M:%S)] q30 finished, m3=$M3, q33 begin" >> $L
sleep 10

freeg=$(df -BG /root/autodl-tmp | tail -1 | awk '{print $4}' | tr -d 'G')
if [ "$freeg" -lt 6 ]; then
  echo "[$(date +%H:%M:%S)] DISK GUARD ABORT free=${freeg}G" >> $L; exit 2
fi

# GPU1：MetroPT-2022 m0 基线补种子 → m1 s789
(
  for s in 123 456; do
    CUDA_VISIBLE_DEVICES=1 $P e5_arms.py --arm m0 --seed $s --ep 40 \
        > logs_results/e5_m0_seed${s}.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE e5_m0_s${s} rc=$?" >> $L
  done
  CUDA_VISIBLE_DEVICES=1 $P e5_arms.py --arm m1 --seed 789 --ep 40 \
      > logs_results/e5_m1_seed789.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE e5_m1_s789 rc=$?" >> $L
  if [ "$M3" = "ok" ]; then
    CUDA_VISIBLE_DEVICES=1 $P e5_m3_arms.py --arm m0 --seed 123 --ep 40 \
        > logs_results/e5_m3_m0_seed123.log 2>&1
    echo "[$(date +%H:%M:%S)] DONE m3_m0_s123 rc=$?" >> $L
  fi
  echo "[$(date +%H:%M:%S)] GPU1 block done" >> $L
) &
B1=$!

# GPU0：C12 next s2024 → n=5，随后 MetroPT-3 m2 补两个种子
(
  CUDA_VISIBLE_DEVICES=0 $P c12_shortcut_break.py --mode next --seed 2024 --ep 300 \
      > logs_results/c12_next_s2024.log 2>&1
  echo "[$(date +%H:%M:%S)] DONE c12_next_s2024 rc=$?" >> $L
  if [ "$M3" = "ok" ]; then
    for s in 123 789; do
      CUDA_VISIBLE_DEVICES=0 $P e5_m3_arms.py --arm m2 --seed $s --ep 40 \
          > logs_results/e5_m3_m2_seed${s}.log 2>&1
      echo "[$(date +%H:%M:%S)] DONE m3_m2_s${s} rc=$?" >> $L
    done
  fi
  echo "[$(date +%H:%M:%S)] GPU0 block done" >> $L
) &
B0=$!

wait $B0 $B1
echo "[$(date +%H:%M:%S)] q33 ALL DONE" >> $L
df -h /root/autodl-tmp | tail -1 >> $L
