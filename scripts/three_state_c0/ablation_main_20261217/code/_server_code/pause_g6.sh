#!/bin/bash
# 创造关机窗口：停止刚启动0进度的interp scale s2024（无损，重启后重跑），
# 让extrap shift s42正常完成后暂停全部G6队列。
Q=/root/autodl-tmp/code/runs/ablation_main_20261217/G6_unseen_conditions
LOG=$Q/logs/pause.log
echo "=== pause sequence start $(date '+%F %T') ===" >> "$LOG"
# 1) 停止interp侧：s2024刚启动(0进度)，杀python+queue+gate（无损）
kill 91336 2>/dev/null && echo "killed interp s2024 python (just started, 0 progress, will rerun)" >> "$LOG"
kill 81935 2>/dev/null && echo "killed interp queue bash" >> "$LOG"
kill 61180 2>/dev/null && echo "killed interp gate" >> "$LOG"
echo "interp_scale_s2024 stopped_at_start_will_rerun_after_resume $(date '+%F %T')" >> "$Q/logs/queue_gpu0.log"
# 2) 等extrap shift s42正常完成
while [ ! -f "$Q/per_seed/g6_extrap_shift_s42.json" ] && [ ! -f "$Q/per_seed/g6_extrap_shift_s42.FAILED.json" ]; do
  sleep 30
done
echo "extrap shift s42 terminal $(date '+%F %T')" >> "$LOG"
# 3) 暂停extrap侧与收尾链
kill 89981 2>/dev/null && echo "killed extrap queue bash" >> "$LOG"
kill 64391 2>/dev/null && echo "killed extrap gate" >> "$LOG"
kill 87343 2>/dev/null && echo "killed autofinish" >> "$LOG"
touch "$Q/PAUSED"
echo "terminal_count=$(ls $Q/per_seed/ | wc -l)" >> "$LOG"
echo "=== G6 PAUSED $(date '+%F %T') ===" >> "$LOG"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> "$LOG"
