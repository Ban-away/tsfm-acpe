#!/bin/bash
LOG=/root/autodl-tmp/queue_gpu1.log
echo "=== GPU1 Queue started: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

run_task() {
    local name=$1; local cmd=$2
    echo "[$(date)] >>> $name" >> $LOG
    eval "$cmd"
    echo "[$(date)] $name DONE" >> $LOG
}

# 等待消融完成（GPU1空闲）
while pgrep -f 'ablation_v2.*restoreIN' > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] restoreIN ablation done, GPU1 free" >> $LOG

# P3-3: Petrobras多种子CI s123
run_task "Petrobras_s123" "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/opt_runner.py --dataset petrobras --W 30 --EP 100 --BS 16 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/opt_petrobras_w30_s123.log 2>&1"

# P3-3: Petrobras多种子CI s456
run_task "Petrobras_s456" "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/opt_runner.py --dataset petrobras --W 30 --EP 100 --BS 16 --n_sensors 14 --seed 456 > /root/autodl-tmp/logs_results/opt_petrobras_w30_s456.log 2>&1"

# P3-3: HAI 22.04多种子 s123
run_task "HAI2204_s123" "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/opt_runner.py --dataset hai --W 30 --EP 300 --BS 32 --n_sensors 14 --seed 123 > /root/autodl-tmp/logs_results/opt_hai_w30_s123.log 2>&1"

# P2-5: FDI-Bench DS01 E1清洗
run_task "E1_DS01" "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/e1_ds02.py --dataset DS01 --seed 42 > /root/autodl-tmp/logs_results/e1_ds01_seed42.log 2>&1"

# P3-1: TSB-UAD-Public采样检测（取部分文件）
run_task "TSB-UAD采样" "CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/tsb_uad_sample.py > /root/autodl-tmp/logs_results/sup_tsb_uad.log 2>&1"

echo "=== GPU1 Queue ALL DONE: $(date) ===" >> $LOG
