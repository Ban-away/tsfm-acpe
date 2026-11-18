#!/bin/bash
# q28（双卡并行）：E5 m0/m1 补种子，替代被实例重启打断的 q27
# 起因：18:24 启动的 q27 在 18:28 前后因容器重启被硬杀（progress 无 DONE/FAIL 行，
#      e5_m1_seed123.json 未生成），无数据损失；重启后实例变为双卡、磁盘恢复至 25G。
# 目的：m0/m1 目前各仅 seed42 单点，需补至 n=3 以支撑"窗级 cond 无效 / 逐 token 有效"。
# 守卫：可用磁盘 <5G 跳过；成功判据 = json 存在且 >700B（磁盘满时退出码不可信）。
P=/root/miniconda3/bin/python
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=logs_results/q28.progress
avail() { df -BG --output=avail /root/autodl-tmp | tail -1 | tr -dc '0-9'; }

echo "[$(date +%H:%M:%S)] q28 start (dual-GPU E5 m0/m1 backfill) disk=$(avail)G gpus=$(nvidia-smi -L | wc -l)" >> $LOG

run() {  # $1=gpu $2=arm $3=seed
  A=$(avail)
  if [ "$A" -lt 5 ]; then
    echo "[$(date +%H:%M:%S)] SKIP e5_${2}_s${3} gpu${1} (disk ${A}G)" >> $LOG; return
  fi
  J=/root/autodl-tmp/logs_results/e5_${2}_seed${3}.json
  L=logs_results/e5_${2}_s${3}.log
  echo "[$(date +%H:%M:%S)] START e5_${2}_s${3} gpu${1} disk=$(avail)G" >> $LOG
  CUDA_VISIBLE_DEVICES=$1 $P e5_arms.py --arm "$2" --ep 40 --bs 16 --acc 2 --per-epoch 2048 \
      --seed "$3" --out $J > $L 2>&1
  RC=$?
  if [ -s "$J" ] && [ "$(stat -c%s $J)" -gt 700 ]; then
    echo "[$(date +%H:%M:%S)] DONE e5_${2}_s${3} gpu${1} rc=$RC $(stat -c%s $J)B disk=$(avail)G" >> $LOG
  else
    echo "[$(date +%H:%M:%S)] FAIL e5_${2}_s${3} gpu${1} rc=$RC NO_VALID_JSON disk=$(avail)G" >> $LOG
  fi
}

run 0 m1 123 &
run 1 m1 456 &
wait
run 0 m0 123 &
run 1 m0 456 &
wait
echo "[$(date +%H:%M:%S)] q28 ALL DONE disk=$(avail)G" >> $LOG
