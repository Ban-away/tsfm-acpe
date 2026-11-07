#!/bin/bash
# === GPU1配置切换监控：beta_0.0005完成后杀掉12配置版，启动精简版 ===
# 原因：gpu1_urgent.py的12配置中6个与GPU0/GPU2 universal重复
# 解决：GPU1只跑5个不重复配置，其余由GPU0/GPU2分担
#
# GPU1负责(5配置): C0_all_winners, loss_mae, beta_0.0005, C0_EP300, C5_cfg4
# GPU0 universal(4配置): batch_128, EP_500, C0_gc_default, C0_loss_mse
# GPU2 universal(3配置): STR_20, lr_head_1.5e-3, C0_lr_default
#
# 监控逻辑：等GPU1日志出现 "=> beta_0.0005"（结果行，非section标题）后杀旧进程
# 然后启动chronos_universal_val.py只跑C0_EP300,C5_cfg4（写同一个JSON，断点续跑）

setsid bash -c '
LOG=/tmp/gpu1_switch.log
echo "[$(date +%H:%M)] GPU1切换监控启动，等beta_0.0005完成" > $LOG

# 等beta_0.0005结果行出现（"=> beta_0.0005"是结果行，"=== beta_0.0005 ==="是标题）
while ! grep -q "=> beta_0.0005" /tmp/gpu1_urgent.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M)] beta_0.0005完成，杀掉gpu1_urgent.py" >> $LOG

# 杀掉gpu1_urgent.py（C0_all_winners/loss_mae/beta_0.0005已完成，写入JSON）
pkill -f gpu1_urgent
sleep 5

# 确认GPU1空闲
while pgrep -f "gpu1_urgent\|chronos.*--gpu 1" > /dev/null 2>&1; do sleep 10; done
echo "[$(date +%H:%M)] GPU1空闲，启动精简版C0_EP300+C5_cfg4" >> $LOG

# 启动精简版：只跑C0_EP300和C5_cfg4（写chronos_universal_gpu1.json，断点续跑）
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 \
  /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py \
  --configs C0_EP300,C5_cfg4 --gpu 1 \
  > /tmp/universal_gpu1.log 2>&1
echo "[$(date +%H:%M)] GPU1精简版完成" >> $LOG
touch /tmp/pipeline_gpu1_done
' </dev/null >/dev/null 2>&1 &

echo "GPU1切换监控已启动"
echo "等beta_0.0005完成后 → 杀gpu1_urgent.py → 启动C0_EP300+C5_cfg4"
echo "结果: GPU1跑5配置(不重复), GPU0跑4配置, GPU2跑3配置, 总计12配置无重复"
