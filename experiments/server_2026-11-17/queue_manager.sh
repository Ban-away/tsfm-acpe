#!/bin/bash
# P1/P2任务队列管理器：自动检测GPU空闲并执行下一个任务
LOG=/root/autodl-tmp/queue_manager.log
echo "=== Queue Manager started: $(date) ===" >> $LOG

export PYTHONPATH=/root/autodl-tmp/code/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/root/miniconda3/bin/python

# 任务队列：(任务名, GPU, 命令)
# 按P1优先级排序

run_task() {
    local name=$1
    local gpu=$2
    local cmd=$3
    echo "[$(date)] >>> $name on GPU${gpu}" >> $LOG
    eval "$cmd"
    echo "[$(date)] $name DONE" >> $LOG
}

# 等待GPU空闲的函数
wait_gpu() {
    local gpu=$1
    while true; do
        local util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader -i $gpu 2>/dev/null | tr -d ' %')
        local mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i $gpu 2>/dev/null | tr -d ' MiB')
        if [ "$util" -lt 10 ] && [ "$mem" -lt 500 ]; then
            echo "GPU${gpu} is free (util=$util%, mem=${mem}MiB)" >> $LOG
            break
        fi
        sleep 60
    done
}

# === P1-1: E3 A s456 (BS=8防OOM) ===
wait_gpu 0
E3_DIR=$(find /root/autodl-tmp/code/experiments/supplement/E3* -type d 2>/dev/null | head -1)
E3_SCRIPT="$E3_DIR/e3_four_arm.py"
# 修改BS=64为BS=8
sed -i 's/BS=64/BS=8/' "$E3_SCRIPT" 2>/dev/null
run_task "E3_A_none_s456" 0 "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY '$E3_SCRIPT' --arm A --seed 456 > /root/autodl-tmp/logs_results/e3_A_none_seed456_final.log 2>&1"
# 恢复BS
sed -i 's/BS=8/BS=64/' "$E3_SCRIPT" 2>/dev/null

# === P1-1: E3 B s42 (BS=8) ===
wait_gpu 0
sed -i 's/BS=64/BS=8/' "$E3_SCRIPT" 2>/dev/null
run_task "E3_B_corrected_s42" 0 "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY '$E3_SCRIPT' --arm B --seed 42 > /root/autodl-tmp/logs_results/e3_B_corrected_seed42_final.log 2>&1"
sed -i 's/BS=8/BS=64/' "$E3_SCRIPT" 2>/dev/null

# === P1-2: E6 offset 35-60 ===
wait_gpu 0
for OFF in 35 40 45 50 55 60; do
    run_task "E6_off${OFF}" 0 "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src $PY '$E3_DIR/../E6_TSB_AD*/e6_tsb_ad.py' --gpu 0 --seed 42 --max_files 5 --offset $OFF > /root/autodl-tmp/logs_results/e6_gpu0_off${OFF}.log 2>&1"
done

# === P1-3: MOMENT服务器验证 ===
wait_gpu 0
run_task "MOMENT" 0 "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/all_supplement_v2.py --task moment > /root/autodl-tmp/logs_results/sup_moment_v2.log 2>&1"

# === P1-4: Moirai服务器验证 ===
wait_gpu 0
run_task "Moirai" 0 "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY -c \"
from uni2ts.model.moirai.module import MoiraiModule
import torch
m = MoiraiModule.from_pretrained('/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base')
print(type(m))
\" > /root/autodl-tmp/logs_results/sup_moirai_test.log 2>&1"

# === P2-3: Zenodo数据源统一 ===
wait_gpu 0
run_task "Zenodo统一" 0 "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 42 > /root/autodl-tmp/logs_results/sup_zenodo_unified.log 2>&1"

# === P2-1: CWRU轴承振动(FFT特征化) ===
wait_gpu 0
run_task "CWRU_FFT" 0 "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/cwru_fft.py > /root/autodl-tmp/logs_results/sup_cwru_fft.log 2>&1"

echo "=== Queue Manager ALL DONE: $(date) ===" >> $LOG
