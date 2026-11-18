#!/bin/bash
LOG=/root/autodl-tmp/queue_gpu3.log
echo "=== GPU3 Queue started: $(date) ===" >> $LOG
export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python
E3_DIR=$(find /root/autodl-tmp/code/experiments/supplement/E3* -type d 2>/dev/null | head -1)
E3_SCRIPT="$E3_DIR/e3_four_arm.py"
E6_DIR=$(find /root/autodl-tmp/code/experiments/supplement/E6* -type d 2>/dev/null | head -1)
E6_SCRIPT="$E6_DIR/e6_tsb_ad.py"

run_task() {
    local name=$1; local cmd=$2
    echo "[$(date)] >>> $name" >> $LOG
    eval "$cmd"
    echo "[$(date)] $name DONE" >> $LOG
}

# P1-1: E3 A s456 (BS=8)
sed -i 's/BS=64/BS=8/' "$E3_SCRIPT" 2>/dev/null
run_task "E3_A_s456" "CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY '$E3_SCRIPT' --arm A --seed 456 > /root/autodl-tmp/logs_results/e3_A_none_seed456_final.log 2>&1"

# P1-1: E3 B s42
run_task "E3_B_s42" "CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY '$E3_SCRIPT' --arm B --seed 42 > /root/autodl-tmp/logs_results/e3_B_corrected_seed42_final.log 2>&1"
sed -i 's/BS=8/BS=64/' "$E3_SCRIPT" 2>/dev/null

# P1-2: E6 offset 35-60
for OFF in 35 40 45 50 55 60; do
    run_task "E6_off${OFF}" "CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/autodl-tmp/code/src $PY '$E6_SCRIPT' --gpu 3 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu3_off${OFF}_v2.log 2>&1"
done

# P1-3: MOMENT
run_task "MOMENT" "CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/all_supplement_v2.py --task moment > /root/autodl-tmp/logs_results/sup_moment_v2.log 2>&1"

# P2-3: Zenodo统一
run_task "Zenodo统一" "CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_unified.log 2>&1"

# P2-1: CWRU FFT
run_task "CWRU_FFT" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/cwru_fft.py > /root/autodl-tmp/logs_results/sup_cwru_fft.log 2>&1"

echo "=== GPU3 Queue ALL DONE: $(date) ===" >> $LOG
