#!/bin/bash
# === 最简单的任务衔接：setsid bash -c，顺序执行 ===
# B0j完成后自动启动universal，不需要外部监控脚本

# GPU0: B0j完成 → universal(batch_128,EP_500,C0_gc_default,C0_loss_mse)
setsid bash -c '
echo "[$(date +%H:%M)] GPU0衔接启动，等B0j完成" > /tmp/link_gpu0.log
while pgrep -f "chronos_b0j.*--gpu 0" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] B0j完成，启动universal" >> /tmp/link_gpu0.log
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs batch_128,EP_500,C0_gc_default,C0_loss_mse --gpu 0 > /tmp/universal_gpu0.log 2>&1
echo "[$(date +%H:%M)] universal完成" >> /tmp/link_gpu0.log
' </dev/null >/dev/null 2>&1 &

# GPU2: B0j完成 → universal(STR_20,lr_head_1.5e-3,C0_lr_default)
setsid bash -c '
echo "[$(date +%H:%M)] GPU2衔接启动，等B0j完成" > /tmp/link_gpu2.log
while pgrep -f "chronos_b0j.*--gpu 2" > /dev/null 2>&1; do sleep 30; done
echo "[$(date +%H:%M)] B0j完成，启动universal" >> /tmp/link_gpu2.log
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs STR_20,lr_head_1.5e-3,C0_lr_default --gpu 2 > /tmp/universal_gpu2.log 2>&1
echo "[$(date +%H:%M)] universal完成" >> /tmp/link_gpu2.log
' </dev/null >/dev/null 2>&1 &

# GPU1: beta_0.0005完成 → 杀gpu1_urgent → combo_EP400_lr5e-3,C0_EP300,C5_cfg4
setsid bash -c '
echo "[$(date +%H:%M)] GPU1衔接启动，等beta_0.0005完成" > /tmp/link_gpu1.log
while ! grep -q "=> beta_0.0005" /tmp/gpu1_urgent.log 2>/dev/null; do sleep 30; done
echo "[$(date +%H:%M)] beta_0.0005完成，切换" >> /tmp/link_gpu1.log
pkill -f gpu1_urgent; sleep 5
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/root/autodl-tmp/code/src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 /root/miniconda3/bin/python /root/autodl-tmp/code/experiments/tuning/chronos_universal_val.py --configs combo_EP400_lr5e-3,C0_EP300,C5_cfg4 --gpu 1 > /tmp/universal_gpu1.log 2>&1
echo "[$(date +%H:%M)] 完成" >> /tmp/link_gpu1.log
' </dev/null >/dev/null 2>&1 &

echo "3GPU衔接已部署（setsid bash -c，顺序执行）"
echo "GPU0: B0j完成 → universal(batch_128,EP_500,C0_gc_default,C0_loss_mse)"
echo "GPU1: beta_0.0005完成 → combo_EP400_lr5e-3,C0_EP300,C5_cfg4"
echo "GPU2: B0j完成 → universal(STR_20,lr_head_1.5e-3,C0_lr_default)"
