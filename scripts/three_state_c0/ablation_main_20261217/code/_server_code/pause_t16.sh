#!/bin/bash
# 第4卡关机窗口：暂停t16三队列+P1-B等待器，当前run正常完成不中断
O=/root/autodl-tmp/code/runs/ablation_main_20261217/T16_matched
LOG=$O/logs/pause.log
echo "=== pause start $(date '+%F %T') ===" >> "$LOG"
touch "$O/PAUSED"
# 杀队列bash（当前python子进程继续完成）+门控
kill 29968 2>/dev/null && echo "killed gpu0 extrap full queue" >> "$LOG"
kill 29969 2>/dev/null && echo "killed gpu1 extrap nofilm queue" >> "$LOG"
kill 26958 2>/dev/null && echo "killed gpu2 interp nofilm queue" >> "$LOG"
kill 18145 2>/dev/null && echo "killed t16 gate" >> "$LOG"
# 暂停P1-B等待器+收尾
pkill -f 'p1b_wait_launch.sh' && echo "killed p1b waiter" >> "$LOG"
pkill -f 'p1b_autofinish.sh' && echo "killed p1b autofinish" >> "$LOG"
sleep 2
echo "--- remaining t16/p1b procs (python继续) ---" >> "$LOG"
ps aux | grep -E 't16_runner|p0_ncm|t16_arm_queue|t16_gate|p1b_wait' | grep -v grep | awk '{print $2, $12, $13, $14, $15}' >> "$LOG"
echo "terminal_count=$(ls $O/per_seed/*.json 2>/dev/null | wc -l)" >> "$LOG"
echo "=== paused, current runs finishing $(date '+%F %T') ===" >> "$LOG"
cat "$LOG"
