#!/bin/bash
# v0queue20_c16：航发气路基准三臂（C16）
# 臂：a0=无FiLM  a1=FiLM(真实cond)  a2=FiLM(训练时打乱cond)
# 设计：5 状态 × 4 温度训练（仅 NonFault 进训练），测试 5 状态 × 2 个不可见温度
#       按温度分层报告 TPR/FPR —— 直接回答"跨工况下检测是否退化"
# 用法：bash v0queue20_c16.sh <GPU_ID> <列表文件>
#   列表文件每行 "<arm> <seed>"，由外层拆分两张卡
cd /root/autodl-tmp || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GPU=${1:-0}
LIST=${2:?需要列表文件}
TAG=${3:-g$GPU}
LOG=logs_results/v0queue20_${TAG}.progress
: > $LOG
echo "[$(date +%H:%M:%S)] QUEUE20 start GPU=$GPU list=$LIST" >> $LOG

while read -r arm seed; do
  [ -z "$arm" ] && continue
  echo "[$(date +%H:%M:%S)] === C16 $arm s$seed start ===" >> $LOG
  CUDA_VISIBLE_DEVICES=$GPU /root/miniconda3/bin/python c4_arms.py \
      --arm "$arm" --seed "$seed" --ep 40 --bs 8 --acc 4 --per-epoch 2048 \
      > "logs_results/c4_${arm}_s${seed}.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] === C16 $arm s$seed done rc=$rc ===" >> $LOG
  if [ $rc -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] !! rc!=0，见 c4_${arm}_s${seed}.log" >> $LOG
  fi
done < "$LIST"

echo "QUEUE20_${TAG}_ALL_DONE" >> $LOG
