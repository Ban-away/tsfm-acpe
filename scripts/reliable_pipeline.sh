#!/bin/bash
# === 可靠的3GPU pipeline（基于pgrep进程检查，不用grep日志）===
# 设计原则：
# 1. 用 pgrep 检查进程是否存活（比grep日志可靠）
# 2. python命令前台执行（bash自动wait，完成才继续）
# 3. 每步写状态文件，可追溯
# 4. setsid后台运行，不受SSH断开影响

ENV="CUDA_VISIBLE_DEVICES=X PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1"
PY=/root/miniconda3/bin/python
RES=/root/autodl-tmp/code/runs/full_validation

# ============================================================
# GPU0 pipeline: 等combo完成 → B0j(3配置) → universal(4配置)
# ============================================================
setsid bash -c '
LOG=/tmp/pipeline_gpu0.log
echo "[$(date +%H:%M)] GPU0 pipeline启动，等待combo完成" > $LOG

# 等combo进程结束（pgrep检查进程存活，比grep日志可靠）
while pgrep -f "chronos_combo.*--gpu 0" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] combo完成，启动B0j" >> $LOG

# B0j预训练层策略（3配置）
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  $PY /root/autodl-tmp/chronos_b0j_strategy.py \
  --configs freeze_2,layerwise_decay,kl_anneal_linear --gpu 0 \
  > /tmp/b0j_gpu0.log 2>&1
echo "[$(date +%H:%M)] B0j完成，启动universal" >> $LOG

# universal验证集协议（4配置）
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  $PY /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs batch_128,EP_500,C0_gc_default,C0_loss_mse --gpu 0 \
  > /tmp/universal_gpu0.log 2>&1
echo "[$(date +%H:%M)] universal完成，GPU0 pipeline结束" >> $LOG
touch /tmp/pipeline_gpu0_done
' </dev/null >/dev/null 2>&1 &

# ============================================================
# GPU2 pipeline: 等combo完成 → B0j(2配置) → universal(3配置)
# ============================================================
setsid bash -c '
LOG=/tmp/pipeline_gpu2.log
echo "[$(date +%H:%M)] GPU2 pipeline启动，等待combo完成" > $LOG

# 等combo进程结束
while pgrep -f "chronos_combo.*--gpu 2" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] combo完成，启动B0j" >> $LOG

# B0j预训练层策略（2配置）
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  $PY /root/autodl-tmp/chronos_b0j_strategy.py \
  --configs freeze_4,kl_anneal_cyclical --gpu 2 \
  > /tmp/b0j_gpu2.log 2>&1
echo "[$(date +%H:%M)] B0j完成，启动universal" >> $LOG

# universal验证集协议（3配置）
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  $PY /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs STR_20,lr_head_1.5e-3,C0_lr_default --gpu 2 \
  > /tmp/universal_gpu2.log 2>&1
echo "[$(date +%H:%M)] universal完成，GPU2 pipeline结束" >> $LOG
touch /tmp/pipeline_gpu2_done
' </dev/null >/dev/null 2>&1 &

# GPU1已在跑gpu1_urgent.py（12配置），无需额外pipeline
# gpu1_urgent.py自带断点续跑（检查JSON跳过已完成配置）

echo "=== 可靠pipeline已启动 ==="
echo "GPU0: 等combo完成 → B0j(freeze_2,layerwise_decay,kl_anneal_linear) → universal(batch_128,EP_500,C0_gc_default,C0_loss_mse)"
echo "GPU1: gpu1_urgent.py运行中（12配置，C0_all_winners最优先）"
echo "GPU2: 等combo完成 → B0j(freeze_4,kl_anneal_cyclical) → universal(STR_20,lr_head_1.5e-3,C0_lr_default)"
echo ""
echo "机制: pgrep检查进程存活（非grep日志），python前台执行自动wait"
echo "断点续跑: 脚本检查JSON跳过已完成配置"
echo "状态文件: /tmp/pipeline_gpu{0,2}_done 标记完成"
