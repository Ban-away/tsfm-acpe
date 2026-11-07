#!/bin/bash
# === GPU1切换脚本v2：beta_0.0005完成后杀掉12配置版，启动精简版+交互验证 ===
# GPU1切换后跑(3配置): C0_EP300, C5_cfg4, combo_EP400_lr5e-3
# 剩余5个组合配置由GPU0/GPU2 universal完成后追加

# 先杀掉旧切换脚本(v1)
pkill -f 'gpu1_switch' 2>/dev/null

setsid bash -c '
LOG=/tmp/gpu1_switch_v2.log
echo "[$(date +%H:%M)] GPU1切换v2启动，等beta_0.0005完成" > $LOG

# 等beta_0.0005结果行出现
while ! grep -q "=> beta_0.0005" /tmp/gpu1_urgent.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M)] beta_0.0005完成，杀掉gpu1_urgent.py" >> $LOG

pkill -f gpu1_urgent
sleep 5

# 确认GPU1空闲
while pgrep -f "gpu1_urgent" > /dev/null 2>&1; do sleep 10; done
echo "[$(date +%H:%M)] GPU1空闲，启动C0_EP300+C5_cfg4+combo_EP400_lr5e-3" >> $LOG

# 启动3个配置（leave-one-out最优先 + EP+lr唯一未测的两两组合）
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs C0_EP300,C5_cfg4,combo_EP400_lr5e-3 --gpu 1 \
  > /tmp/universal_gpu1_v2.log 2>&1
echo "[$(date +%H:%M)] GPU1 v2完成" >> $LOG
touch /tmp/pipeline_gpu1_done
' </dev/null >/dev/null 2>&1 &

# === 追加配置监控：GPU2 universal完成后启动3个不含EP的组合 ===
setsid bash -c '
LOG=/tmp/gpu2_append.log
echo "[$(date +%H:%M)] GPU2追加监控启动，等universal完成" > $LOG

# 等GPU2 universal完成（pipeline_gpu2_done标记文件出现）
while [ ! -f /tmp/pipeline_gpu2_done ]; do sleep 60; done
echo "[$(date +%H:%M)] GPU2 universal完成，启动追加组合配置" >> $LOG

# 3个不含EP的两两组合
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs combo_gc2.0_huber,combo_gc2.0_lr5e-3,combo_huber_lr5e-3 --gpu 2 \
  > /tmp/universal_gpu2_append.log 2>&1
echo "[$(date +%H:%M)] GPU2追加完成" >> $LOG
' </dev/null >/dev/null 2>&1 &

# === 追加配置监控：GPU0 universal完成后启动2个三变量组合 ===
setsid bash -c '
LOG=/tmp/gpu0_append.log
echo "[$(date +%H:%M)] GPU0追加监控启动，等universal完成" > $LOG

# 等GPU0 universal完成（pipeline_gpu0_done标记文件出现）
while [ ! -f /tmp/pipeline_gpu0_done ]; do sleep 60; done
echo "[$(date +%H:%M)] GPU0 universal完成，启动追加组合配置" >> $LOG

# 2个三变量组合（去掉负交互的EP或gc）
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs combo_EP400_huber_lr5e-3,combo_gc2.0_huber_lr5e-3 --gpu 0 \
  > /tmp/universal_gpu0_append.log 2>&1
echo "[$(date +%H:%M)] GPU0追加完成" >> $LOG
' </dev/null >/dev/null 2>&1 &

echo "=== GPU1切换v2 + 追加配置监控已启动 ==="
echo "GPU1: beta_0.0005完成后 → C0_EP300, C5_cfg4, combo_EP400_lr5e-3 (3配置)"
echo "GPU2: universal完成后 → combo_gc2.0_huber, combo_gc2.0_lr5e-3, combo_huber_lr5e-3 (3配置)"
echo "GPU0: universal完成后 → combo_EP400_huber_lr5e-3, combo_gc2.0_huber_lr5e-3 (2配置)"
echo "总计新增: 8配置（含3个leave-one-out + 6个交互验证 + C5锚点）"
