#!/bin/bash
LOG=/root/autodl-tmp/queue_gpu0.log
echo "=== GPU0 Queue started: $(date) ===" >> $LOG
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

# 等待消融完成（GPU0空闲）
while pgrep -f 'ablation_baseline\|ablation_v2' > /dev/null 2>&1; do
    sleep 30
done
echo "[$(date)] Ablation completed, GPU0 free" >> $LOG

# 读取消融最终结果
echo "[$(date)] Reading ablation results..." >> $LOG
for name in full restoreIN random_init; do
    if [ -f "/root/autodl-tmp/logs_results/ablation_${name}.json" ]; then
        echo "  ${name}: $(cat /root/autodl-tmp/logs_results/ablation_${name}.json | head -5)" >> $LOG
    fi
done

# P1-4: Moirai验证
run_task "Moirai验证" "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY -c \"
import sys; sys.path.insert(0,'/root/autodl-tmp/code/src')
from uni2ts.model.moirari.module import MoiraiModule
import torch
print('Loading Moirai...')
m = MoiraiModule.from_pretrained('/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base')
print(f'Moirai loaded: {type(m)}')
\" > /root/autodl-tmp/logs_results/sup_moirai_test.log 2>&1"

# P2-4: noRecon消融@全量（预测替代重构）
run_task "noRecon全量" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/all_supplement.py --task norecon > /root/autodl-tmp/logs_results/ablation_noRecon_fulldata.log 2>&1"

# P2-2: XJTU-SY轴承振动（降采样+FFT）
run_task "XJTU_SY_FFT" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/xjtu_fft.py > /root/autodl-tmp/logs_results/sup_xjtu_fft.log 2>&1"

echo "=== GPU0 Queue ALL DONE: $(date) ===" >> $LOG
