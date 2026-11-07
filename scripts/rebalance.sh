#!/bin/bash
# GPU任务重新分配脚本
# 杀掉旧的等待进程
pkill -f 'while ! grep' 2>/dev/null

# GPU1: loss_mae完成后杀旧脚本，启动精简版(4配置)
setsid bash -c 'while ! grep -q "loss_mae" /tmp/b0f_val.log 2>/dev/null; do sleep 30; done; pkill -f chronos_b0f_val 2>/dev/null; sleep 3; CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs beta_0.0005,C0_all_winners,C0_EP300,C5_cfg4 --gpu 1 > /tmp/universal_gpu1.log 2>&1' </dev/null >/dev/null 2>&1 &

# GPU0: combo+B0j完成后启动(4配置)
setsid bash -c 'while ! grep -q "DONE" /tmp/combo_gpu0.log 2>/dev/null; do sleep 30; done; while ! grep -q "DONE" /tmp/b0j_gpu0.log 2>/dev/null; do sleep 30; done; sleep 5; CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs batch_128,EP_500,C0_gc_default,C0_loss_mse --gpu 0 > /tmp/universal_gpu0.log 2>&1' </dev/null >/dev/null 2>&1 &

# GPU2: combo+B0j完成后启动(3配置)
setsid bash -c 'while ! grep -q "DONE" /tmp/combo_gpu2.log 2>/dev/null; do sleep 30; done; while ! grep -q "DONE" /tmp/b0j_gpu2.log 2>/dev/null; do sleep 30; done; sleep 5; CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs STR_20,lr_head_1.5e-3,C0_lr_default --gpu 2 > /tmp/universal_gpu2.log 2>&1' </dev/null >/dev/null 2>&1 &

echo "REBALANCED: 3GPU任务已重新分配"
echo "GPU1: loss_mae完成后 -> beta_0.0005,C0_all_winners,C0_EP300,C5_cfg4 (4配置)"
echo "GPU0: combo+B0j完成后 -> batch_128,EP_500,C0_gc_default,C0_loss_mse (4配置)"
echo "GPU2: combo+B0j完成后 -> STR_20,lr_head_1.5e-3,C0_lr_default (3配置)"
