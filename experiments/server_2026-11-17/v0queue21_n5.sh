#!/bin/bash
# v0queue21_n5：把 E5 / C16 / C12 全部补到 n>=5 种子
# 用法：bash v0queue21_n5.sh <GPU_ID> <列表文件>
# 列表每行三列：<task> <arg> <seed>   task ∈ {e5, c16, c12}
#   e5  <arm m0|m1|m2> <seed>
#   c16 <arm a0|a1|a2> <seed>
#   c12 <mode next|next_ps> <seed>
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU=${1:-0}
LIST=${2:?需要列表文件}
TAG=${3:-g$GPU}
LOG=logs_results/v0queue21_${TAG}.progress
: > $LOG
echo "[$(date +%H:%M:%S)] QUEUE21 start GPU=$GPU list=$LIST" >> $LOG

n_done=0
while read -r task a b; do
  [ -z "$task" ] && continue
  t_start=$(date +%s)
  echo "[$(date +%H:%M:%S)] === $task $a s$b start ===" >> $LOG
  case "$task" in
    e5)
      CUDA_VISIBLE_DEVICES=$GPU /root/miniconda3/bin/python e5_arms.py \
          --arm "$a" --ep 40 --bs 16 --acc 2 --per-epoch 2048 --seed "$b" \
          > "logs_results/e5_${a}_s${b}.log" 2>&1 ;;
    c16)
      CUDA_VISIBLE_DEVICES=$GPU /root/miniconda3/bin/python c4_arms.py \
          --arm "$a" --seed "$b" --ep 40 --bs 8 --acc 4 --per-epoch 2048 \
          > "logs_results/c4_${a}_s${b}.log" 2>&1 ;;
    c12)
      CUDA_VISIBLE_DEVICES=$GPU /root/miniconda3/bin/python c12_shortcut_break.py \
          --mode "$a" --seed "$b" --ep 300 \
          > "logs_results/c12_${a}_s${b}.log" 2>&1 ;;
    *)
      echo "[$(date +%H:%M:%S)] !! 未知 task=$task，跳过" >> $LOG
      continue ;;
  esac
  rc=$?
  dur=$(( $(date +%s) - t_start ))
  n_done=$((n_done+1))
  echo "[$(date +%H:%M:%S)] === $task $a s$b done rc=$rc dur=${dur}s ===" >> $LOG
  if [ $rc -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] !! rc!=0，见 logs_results/${task}_${a}_s${b}.log" >> $LOG
  fi
done < "$LIST"

echo "[$(date +%H:%M:%S)] QUEUE21_${TAG}_ALL_DONE (n=$n_done)" >> $LOG
