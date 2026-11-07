#!/bin/bash
# GPU2全部后续任务：等seed=999完成 → B3跨数据集
LOG=/tmp/all_tasks_gpu2.log
echo "[$(date)] GPU2任务链启动" > $LOG
echo "[$(date)] 等待seed=999完成..." >> $LOG
while pgrep -f "seed 999" > /dev/null 2>&1; do sleep 30; done
echo "[$(date)] seed=999完成" >> $LOG

for DS in DS01 DS04 DS08c; do
    echo "[$(date)] 启动B3 $DS..." >> $LOG
    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
        /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/cross_dataset/cross_dataset.py \
        --dataset $DS --gpu 2 >> $LOG 2>&1
    echo "[$(date)] $DS完成" >> $LOG
done
echo "[$(date)] GPU2全部任务完成" >> $LOG
