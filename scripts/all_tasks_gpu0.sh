#!/bin/bash
# GPU0全部后续任务：等holdout_u20完成 → B3跨数据集
# bash自动顺序执行，不需要外部监控
LOG=/tmp/all_tasks_gpu0.log
echo "[$(date)] GPU0任务链启动" > $LOG

# 等当前holdout_u20完成
echo "[$(date)] 等待holdout_u20完成..." >> $LOG
while pgrep -f "holdout_u20" > /dev/null 2>&1; do sleep 30; done
echo "[$(date)] holdout_u20完成" >> $LOG

# B3跨数据集（N-CMAPSS子集）
for DS in DS01 DS04 DS05 DS06 DS07 DS08c; do
    echo "[$(date)] 启动B3 $DS..." >> $LOG
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
        /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/cross_dataset/cross_dataset.py \
        --dataset $DS --gpu 0 >> $LOG 2>&1
    echo "[$(date)] $DS完成" >> $LOG
done

echo "[$(date)] GPU0全部任务完成" >> $LOG
