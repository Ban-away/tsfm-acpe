#!/bin/bash
LOG=/root/autodl-tmp/gpu0_fix.log
echo "=== GPU0 Fix Queue: $(date) ===" >> $LOG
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

# 1. Moirai验证（修复拼写：moirari→moirai）
run_task "Moirai验证" "CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY -c "
import sys; sys.path.insert(0,'/root/autodl-tmp/code/src')
from uni2ts.model.moirai.module import MoiraiModule
import torch
print('Loading Moirai...')
m = MoiraiModule.from_pretrained('/root/autodl-tmp/models/Salesforce/moirai-1.1-R-base')
print(f'Moirai loaded: {type(m)}')
# 测试encode
x = torch.randn(2, 1, 60).cuda()
with torch.no_grad():
    out = m(x)
print(f'Output: {type(out)}, shape={out.shape if hasattr(out,"shape") else "?"}')
" > /root/autodl-tmp/logs_results/sup_moirai_fixed.log 2>&1"

# 2. XJTU-SY FFT（修复路径）
run_task "XJTU-SY_FFT" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/xjtu_fft_v2.py > /root/autodl-tmp/logs_results/sup_xjtu_v2.log 2>&1"

# 3. Zenodo s123（检查new_dataset_runner是否支持seed）
run_task "Zenodo_s123" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 123 > /root/autodl-tmp/logs_results/sup_zenodo_s123_v2.log 2>&1"

# 4. Zenodo s456
run_task "Zenodo_s456" "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 $PY /root/autodl-tmp/new_dataset_runner.py --dataset zenodo --W 15 --EP 200 --BS 16 --n_sensors 8 --seed 456 > /root/autodl-tmp/logs_results/sup_zenodo_s456_v2.log 2>&1"

echo "=== GPU0 Fix ALL DONE: $(date) ===" >> $LOG
