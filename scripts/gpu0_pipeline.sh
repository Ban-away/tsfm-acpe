#!/bin/bash
# GPU0: full_seed789 + full_seed999 + CNN-AE_seed42
RES=/root/autodl-tmp/code/runs/full_validation
LOG=/tmp/gpu0_pipeline.log

echo "[$(date)] GPU0启动" > $LOG

# 1. ablation full seed789,999
echo "[$(date)] full seeds 789,999" >> $LOG
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/ablation_multiseed.py --gpu 0 --ablations full --seeds 789,999 >> $LOG 2>&1

# 2. CNN-AE seed42
echo "[$(date)] CNN-AE seed42" >> $LOG
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/baseline_dl_tune.py --gpu 100 --seed 42 --models CNN-AE >> $LOG 2>&1
mv $RES/baseline_dl_tuned_gpu100.json $RES/baseline_dl_cnn_ae_seed42.json 2>/dev/null

echo "[$(date)] GPU0完成" >> $LOG
