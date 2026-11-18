#!/bin/bash
# C12 条件短路消融队列：等 GPU0 的 fd004 队列退出后，串行跑 3 模式 x seed42（EP300）
cd /root/autodl-tmp
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
PY=/root/miniconda3/bin/python

echo "[c12queue] 等待 fd00x 队列退出..."
while pgrep -f "fd00x_armed.py" > /dev/null; do sleep 60; done
echo "[c12queue] GPU0 空闲，开始 C12 队列 $(date)"

for MODE in self next next_ps; do
  echo "[c12queue] === $MODE s42 EP300 start $(date) ==="
  $PY c12_shortcut_break.py --mode $MODE --seed 42 --ep 300 \
    > logs_results/c12_${MODE}_s42.log 2>&1
  echo "[c12queue] === $MODE s42 done rc=$? $(date) ==="
done
echo "[c12queue] C12 队列完成 $(date)"
