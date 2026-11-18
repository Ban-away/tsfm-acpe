#!/bin/bash
# 4卡分发：C2 双臂×3种子 + B42补跑，每卡2 run串行（重启后拉起）
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { # $1=gpu $2=arm $3=seed
  echo "[$(date +%H:%M:%S)] gpu$1 start $2 s$3" >> logs_results/v0queue14.progress
  CUDA_VISIBLE_DEVICES=$1 /root/miniconda3/bin/python verify0_condnorm_ds02_fixed.py --arm $2 --seed $3 --norm global --tag _fixed99 > logs_results/v0fd_${2}_s${3}_fixed99.log 2>&1
  echo "[$(date +%H:%M:%S)] gpu$1 done $2 s$3 rc=$?" >> logs_results/v0queue14.progress
}
case "$1" in
  0) run 0 B 42;       run 0 D-const 456 ;;
  1) run 1 D-shuf 42;  run 1 D-const 42 ;;
  2) run 2 D-shuf 123; run 2 D-const 123 ;;
  3) run 3 D-shuf 456; run 3 D-const 456 ;;
esac
echo "GPU$1 ALL_DONE" >> logs_results/v0queue14.progress
