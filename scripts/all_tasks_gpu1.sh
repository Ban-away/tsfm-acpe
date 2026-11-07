#!/bin/bash
# GPU1全部后续任务：等seed=111完成 → B3跨数据集
LOG=/tmp/all_tasks_gpu1.log
echo "[$(date)] GPU1任务链启动" > $LOG
echo "[$(date)] 等待seed=111完成..." >> $LOG
while pgrep -f "seed 111" > /dev/null 2>&1; do sleep 30; done
echo "[$(date)] seed=111完成" >> $LOG

for DS in DS08a DS05 DS06 DS07; do
    echo "[$(date)] 启动B3 $DS..." >> $LOG
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
        /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/cross_dataset/cross_dataset.py \
        --dataset $DS --gpu 1 >> $LOG 2>&1
    echo "[$(date)] $DS完成" >> $LOG
done
echo "[$(date)] GPU1全部任务完成" >> $LOG
