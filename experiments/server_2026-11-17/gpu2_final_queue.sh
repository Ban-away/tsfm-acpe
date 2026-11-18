#!/bin/bash
LOG=/root/autodl-tmp/gpu2_final_queue.log
echo "=== GPU2 final queue: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
R=/root/autodl-tmp/opt_runner.py

# 1. Petrobras frozen W=30 WD=0.01 (用opt_runner的frozen模式)
echo ">>> Petrobras frozen W=30" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY $R --dataset petrobras --W 30 --EP 50 --BS 16 --n_sensors 14 --frozen --seed 42 > /root/autodl-tmp/logs_results/opt_petrobras_w30_frz.log 2>&1
echo "Petrobras frozen done: $(date)" >> $LOG

# 2. SKAB W=90
echo ">>> SKAB W=90" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY $R --dataset skab --W 90 --EP 100 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/opt_skab_w90.log 2>&1
echo "SKAB W=90 done: $(date)" >> $LOG

# 3. Petrobras W=30 full WD=0.01 (对比frozen)
echo ">>> Petrobras W=30 full" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY $R --dataset petrobras --W 30 --EP 100 --BS 16 --n_sensors 14 --seed 42 > /root/autodl-tmp/logs_results/opt_petrobras_w30_full.log 2>&1
echo "Petrobras W=30 full done: $(date)" >> $LOG

# 4. HAI frozen (试试frozen是否能提升HAI)
echo ">>> HAI frozen W=30" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY $R --dataset hai --W 30 --EP 200 --BS 32 --n_sensors 14 --frozen --seed 42 > /root/autodl-tmp/logs_results/opt_hai_w30_frz.log 2>&1
echo "HAI frozen done: $(date)" >> $LOG

# 5. C-MAPSS FD002 (第二个C-MAPSS子集)
echo ">>> C-MAPSS FD002" >> $LOG
CUDA_VISIBLE_DEVICES=2 $PY /root/autodl-tmp/new_dataset_runner.py --dataset cmapss --W 60 --EP 200 --BS 32 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/opt_cmapss_fd002.log 2>&1
echo "C-MAPSS FD002 done: $(date)" >> $LOG

echo "=== GPU2 ALL DONE: $(date) ===" >> $LOG
