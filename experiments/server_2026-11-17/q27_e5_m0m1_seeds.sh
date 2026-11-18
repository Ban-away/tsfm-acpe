#!/bin/bash
# q27（单卡串行）：E5 m0/m1 补种子 —— 补强"逐 token 条件化才是有效机制"的载荷对比
# 背景：m2fix 已 n=4（mixed FPR 10.95%±3.56），但 m0/m1 仅 seed42 单点
#      （m0 mixed 92.26% / m1 mixed 92.87%），对照不对称是本结论最大弱点。
# 守卫：可用磁盘 <5G 跳过（15:27 ENOSPC 事故教训）；不写 ck 之外的大文件。
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q27.progress
avail() { df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc '0-9'; }

echo "[$(date +%H:%M:%S)] q27 start (E5 m0/m1 seed backfill, single-GPU serial) disk=$(avail)G" >> $LOG

run() {  # $1=arm  $2=seed
  A=$(avail)
  if [ "$A" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] SKIP e5_${1}_s${2} (disk ${A}G)" >> $LOG
    return
  fi
  L=logs_results/e5_${1}_s${2}.log
  echo "[$(date +%H:%M:%S)] START e5_${1}_s${2} disk=$(avail)G" >> $LOG
  CUDA_VISIBLE_DEVICES=0 $P e5_arms.py --arm "$1" --ep 40 --bs 16 --acc 2 --per-epoch 2048 \
      --seed "$2" --out /root/autodl-tmp/logs_results/e5_${1}_seed${2}.json > $L 2>&1
  RC=$?
  if [ -s /root/autodl-tmp/logs_results/e5_${1}_seed${2}.json ]; then
    echo "[$(date +%H:%M:%S)] DONE e5_${1}_s${2} (exit $RC) json=$(stat -c%s /root/autodl-tmp/logs_results/e5_${1}_seed${2}.json)B disk=$(avail)G" >> $LOG
  else
    echo "[$(date +%H:%M:%S)] FAIL e5_${1}_s${2} (exit $RC) NO_JSON disk=$(avail)G" >> $LOG
  fi
}

run m1 123
run m1 456
run m0 123
run m0 456
echo "[$(date +%H:%M:%S)] q27 ALL DONE disk=$(avail)G" >> $LOG
