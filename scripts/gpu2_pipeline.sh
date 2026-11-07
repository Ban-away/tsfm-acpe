#!/bin/bash
# GPU2: noRecon_seed789,999 + CNN-AE_seed456
RES=/root/autodl-tmp/code/runs/full_validation
LOG=/tmp/gpu2_pipeline.log

echo "[$(date)] GPU2启动" > $LOG

# 1. ablation noRecon seed789,999
echo "[$(date)] noRecon seeds 789,999" >> $LOG
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/ablation_multiseed.py --gpu 2 --ablations noRecon --seeds 789,999 >> $LOG 2>&1

# 2. CNN-AE seed456
echo "[$(date)] CNN-AE seed456" >> $LOG
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/baseline_dl_tune.py --gpu 120 --seed 456 --models CNN-AE >> $LOG 2>&1
mv $RES/baseline_dl_tuned_gpu120.json $RES/baseline_dl_cnn_ae_seed456.json 2>/dev/null

echo "[$(date)] GPU2完成" >> $LOG
