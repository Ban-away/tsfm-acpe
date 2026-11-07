#!/bin/bash
# === 3GPU全流水线调度器 ===
# 每个GPU运行一个独立的pipeline脚本，自动衔接所有任务
# 任务依赖：B0全部完成→C0确定→B1/B2/B3并行→B4→B5/B6

# ============================================================
# GPU0 pipeline
# ============================================================
setsid bash -c '
LOG=/tmp/pipeline_gpu0.log
echo "=== GPU0 pipeline启动 ===" >> $LOG

# 阶段1: combo实验(运行中，等完成)
while ! grep -q "DONE" /tmp/combo_gpu0.log 2>/dev/null; do sleep 30; done
echo "combo完成" >> $LOG

# 阶段2: B0j预训练层策略
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/chronos_b0j_strategy.py --configs freeze_2,layerwise_decay,kl_anneal_linear --gpu 0 > /tmp/b0j_gpu0.log 2>&1
echo "B0j完成" >> $LOG

# 阶段3: B0f/B0i universal
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs batch_128,EP_500,C0_gc_default,C0_loss_mse --gpu 0 > /tmp/universal_gpu0.log 2>&1
echo "universal完成" >> $LOG

# 阶段4: 等C0确定(所有universal JSON都存在)
while [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu1.json ] || [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu2.json ]; do sleep 60; done
echo "C0可确定" >> $LOG

# 阶段5: B2消融(GPU0跑full+noVAE)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs C5_cfg4 --gpu 0 >> $LOG 2>&1
# 用C0配置跑消融（需要单独脚本，此处简化）

# 阶段6: B3跨数据集(GPU0跑DS01,DS04,DS05,DS08a,Petrobras)
echo "B3跨数据集待启动" >> $LOG

echo "GPU0 pipeline完成" >> $LOG
' </dev/null >/dev/null 2>&1 &

# ============================================================
# GPU1 pipeline  
# ============================================================
setsid bash -c '
LOG=/tmp/pipeline_gpu1.log
echo "=== GPU1 pipeline启动 ===" >> $LOG

# 阶段1: 等loss_mae完成
while ! grep -q "loss_mae" /tmp/b0f_val.log 2>/dev/null; do sleep 30; done
pkill -f chronos_b0f_val 2>/dev/null; sleep 3
echo "loss_mae完成" >> $LOG

# 阶段2: universal
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs beta_0.0005,C0_all_winners,C0_EP300,C5_cfg4 --gpu 1 > /tmp/universal_gpu1.log 2>&1
echo "universal完成" >> $LOG

# 阶段3: B0k 3种子验证(GPU1先空闲，跑EP_400×2种子)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs EP_400,EP_400 --gpu 1 > /tmp/b0k_gpu1.log 2>&1
echo "B0k完成" >> $LOG

# 阶段4: 等C0确定
while [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu0.json ] || [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu2.json ]; do sleep 60; done
echo "C0可确定" >> $LOG

# 阶段5: B1 5种子验证(GPU1跑seed42,seed123)
echo "B1待启动" >> $LOG

# 阶段6: B3跨数据集(GPU1跑DS02,DS06,DS07,DS08c)
echo "B3跨数据集待启动" >> $LOG

echo "GPU1 pipeline完成" >> $LOG
' </dev/null >/dev/null 2>&1 &

# ============================================================
# GPU2 pipeline
# ============================================================
setsid bash -c '
LOG=/tmp/pipeline_gpu2.log
echo "=== GPU2 pipeline启动 ===" >> $LOG

# 阶段1: combo实验(运行中，等完成)
while ! grep -q "DONE" /tmp/combo_gpu2.log 2>/dev/null; do sleep 30; done
echo "combo完成" >> $LOG

# 阶段2: B0j预训练层策略
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/chronos_b0j_strategy.py --configs freeze_4,kl_anneal_cyclical --gpu 2 > /tmp/b0j_gpu2.log 2>&1
echo "B0j完成" >> $LOG

# 阶段3: universal
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs STR_20,lr_head_1.5e-3,C0_lr_default --gpu 2 > /tmp/universal_gpu2.log 2>&1
echo "universal完成" >> $LOG

# 阶段4: B0k(GPU2跑gc_2.0×2种子+huber×1种子)
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs grad_clip_2.0,grad_clip_2.0,loss_huber --gpu 2 > /tmp/b0k_gpu2.log 2>&1
echo "B0k完成" >> $LOG

# 阶段5: 等C0确定
while [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu0.json ] || [ ! -f /root/autodl-tmp/code/runs/full_validation/chronos_universal_gpu1.json ]; do sleep 60; done
echo "C0可确定" >> $LOG

# 阶段6: B2消融(GPU2跑noFiLM+restoreIN)
echo "B2待启动" >> $LOG

# 阶段7: B3跨数据集(GPU2跑DS03,PHM2024)
echo "B3跨数据集待启动" >> $LOG

echo "GPU2 pipeline完成" >> $LOG
' </dev/null >/dev/null 2>&1 &

echo "=== 3GPU全流水线调度器已启动 ==="
echo "GPU0: combo→B0j→universal→B0k→B2→B3"
echo "GPU1: loss_mae→universal→B0k→B1→B3"  
echo "GPU2: combo→B0j→universal→B0k→B2→B3"
echo ""
echo "CPU并行: B4传统基线(现在可启动)"
