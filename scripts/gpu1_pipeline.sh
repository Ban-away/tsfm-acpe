#!/bin/bash
# GPU1: noVAE_seed789,999 + CNN-AE_seed123
RES=/root/autodl-tmp/code/runs/full_validation
LOG=/tmp/gpu1_pipeline.log

echo "[$(date)] GPU1启动" > $LOG

# 1. ablation noVAE seed789,999
echo "[$(date)] noVAE seeds 789,999" >> $LOG
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/ablation_multiseed.py --gpu 1 --ablations noVAE --seeds 789,999 >> $LOG 2>&1

# 2. CNN-AE seed123
echo "[$(date)] CNN-AE seed123" >> $LOG
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/baseline_dl_tune.py --gpu 110 --seed 123 --models CNN-AE >> $LOG 2>&1
mv $RES/baseline_dl_tuned_gpu110.json $RES/baseline_dl_cnn_ae_seed123.json 2>/dev/null

echo "[$(date)] GPU1完成" >> $LOG
