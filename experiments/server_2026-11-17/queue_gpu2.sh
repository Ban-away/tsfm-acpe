#!/bin/bash
LOG=/root/autodl-tmp/queue_gpu2.log
echo "=== GPU2 Queue started: $(date) ===" >> $LOG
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

# 等待消融完成（GPU2空闲）
while pgrep -f 'ablation_v2.*random_init' > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] random_init ablation done, GPU2 free" >> $LOG

# P3-3: Zenodo整体多种子 s123
run_task "Zenodo_s123" "CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 123 > /root/autodl-tmp/logs_results/sup_zenodo_s123_final.log 2>&1"

# P3-3: Zenodo整体多种子 s456
run_task "Zenodo_s456" "CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/sup_zenodo_s456_final.log 2>&1"

# P3-3: CODLAG多种子 s456
run_task "CODLAG_s456" "CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset codlag --W 30 --EP 200 --BS 16 --n_sensors 14 --seed 456 > /root/autodl-tmp/logs_results/sup_codlag_s456.log 2>&1"

# P3-3: SKAB W=90 full s789（补充第6种子）
run_task "SKAB_s789" "CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/opt_runner.py --dataset skab --W 90 --EP 100 --BS 16 --n_sensors 8 --seed 789 > /root/autodl-tmp/logs_results/opt_skab_w90_full_s789.log 2>&1"

# P3-3: UCI525多种子 s789
run_task "UCI525_s789" "CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/supplement_runner_v2.py --dataset uci525 --W 60 --EP 200 --BS 32 --n_sensors 11 --seed 789 > /root/autodl-tmp/logs_results/sup_uci525_s789.log 2>&1"

echo "=== GPU2 Queue ALL DONE: $(date) ===" >> $LOG
